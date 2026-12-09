# LAYER: Router — Ride Management
# PURPOSE: Syncing rides from Strava and listing them with user ratings merged in.

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.db import get_db
from backend.core.security import get_current_user
from backend.models.db_models import Ride, RideRating
from backend.models.schemas import RideOut, SyncSummary
from backend.services import strava_service, track_service

router = APIRouter(prefix="/api/rides", tags=["rides"])

# Ride.date is Strava's start_date_local, but `after` filters on UTC start time.
# Back off past any timezone offset; rides already stored are skipped anyway.
SYNC_OVERLAP = timedelta(days=2)

# One sync per athlete at a time: overlapping syncs (two tabs, or leaving a page
# mid-sync and syncing again) would both insert the same new rides and the
# second commit would fail on the primary key.
_sync_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)


@router.post("/sync", response_model=SyncSummary)
async def sync_rides(
    db: AsyncSession = Depends(get_db),
    athlete_id: int = Depends(get_current_user),
):
    """
    Fetch activities newer than the latest stored one from Strava and insert
    them into the local DB (the first sync fetches the full history).
    Returns a count of new rides added and the total ride count.
    Refreshes the access token if expired before making any Strava calls.
    """
    async with _sync_locks[athlete_id]:
        access_token = await strava_service.refresh_token_if_needed(athlete_id, db)
        latest = await db.scalar(select(func.max(Ride.date)).where(Ride.athlete_id == athlete_id))
        after = None
        if latest is not None:
            after = int((latest.replace(tzinfo=timezone.utc) - SYNC_OVERLAP).timestamp())
        activities = await strava_service.fetch_activities(access_token, after=after)
        df = strava_service.activities_to_df(activities)

        new_count = 0
        for _, row in df.iterrows():
            existing = await db.get(Ride, int(row["id"]))
            if existing is None:
                ride = Ride(
                    id=int(row["id"]),
                    athlete_id=athlete_id,
                    name=row["name"],
                    activity_type=row.get("activity_type", "ride"),
                    date=datetime.fromisoformat(row["date"].replace("Z", "+00:00")) if row.get("date") else None,
                    distance_mi=row.get("distance_mi"),
                    elevation_ft=row.get("elevation_ft"),
                    moving_time_min=row.get("moving_time_min"),
                    avg_speed_mph=row.get("avg_speed_mph"),
                    avg_watts=row.get("avg_watts") if row.get("avg_watts") == row.get("avg_watts") else None,
                    suffer_score=row.get("suffer_score") if row.get("suffer_score") == row.get("suffer_score") else None,
                    pr_count=int(row["pr_count"]) if row.get("pr_count") == row.get("pr_count") else 0,
                    polyline=row.get("polyline"),
                    start_lat=row.get("start_lat"),
                    start_lng=row.get("start_lng"),
                )
                db.add(ride)
                new_count += 1

        await db.commit()  # backfill reads these rows from its own session
        track_service.start_backfill(athlete_id)

        total_result = await db.execute(
            select(Ride).where(Ride.athlete_id == athlete_id)
        )
        total = len(total_result.scalars().all())

    return SyncSummary(new_rides=new_count, total_rides=total)


@router.get("", response_model=list[RideOut])
async def list_rides(
    limit: int = Query(200, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    athlete_id: int = Depends(get_current_user),
):
    """
    Return cached bike rides for this athlete, with user rating merged in.
    Sorted by date descending (most recent first). Walks/runs and short rides are
    coverage-only and excluded here so they're never rated or fed into the rating
    model.
    """
    rides_result = await db.execute(
        select(Ride).where(
            Ride.athlete_id == athlete_id,
            Ride.activity_type == "ride",
            Ride.distance_mi >= strava_service.MIN_RATED_MILES,
        )
        .order_by(Ride.date.desc())
        .limit(limit)
    )
    rides = rides_result.scalars().all()

    # Load all ratings for this athlete in one query
    ratings_result = await db.execute(
        select(RideRating).where(RideRating.athlete_id == athlete_id)
    )
    ratings_map = {r.ride_id: r.rating for r in ratings_result.scalars().all()}

    output = []
    for r in rides:
        ride_out = RideOut.model_validate(r)
        ride_out.user_rating = ratings_map.get(r.id)
        output.append(ride_out)

    return output
