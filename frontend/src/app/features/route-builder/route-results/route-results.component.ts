// LAYER: Component — Route Results List
// PURPOSE: Displays the list of generated route cards in the sidebar.
//          Clicking a card (or Enter/Space when it has focus) selects that route
//          (highlighted on the map).

import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouteStateService } from '../../../core/services/route-state.service';
import { RouteCardComponent } from '../../../shared/components/route-card/route-card.component';
import { RouteResult } from '../../../core/services/route-api.service';

@Component({
  selector: 'app-route-results',
  standalone: true,
  imports: [CommonModule, RouteCardComponent],
  template: `
    <div class="results" *ngIf="(state.routes$ | async)?.length">
      <h3 class="section-title">Generated Routes</h3>
      <app-route-card
        *ngFor="let route of (state.routes$ | async); let i = index"
        [route]="route"
        [rank]="i + 1"
        [selected]="(state.selectedRoute$ | async)?.id === route.id"
        tabindex="0"
        role="button"
        [attr.aria-pressed]="(state.selectedRoute$ | async)?.id === route.id"
        (click)="state.selectRoute(route)"
        (keydown.enter)="state.selectRoute(route)"
        (keydown.space)="$event.preventDefault(); state.selectRoute(route)"
      ></app-route-card>
    </div>
  `,
  styles: [`
    .results { display: flex; flex-direction: column; gap: 0.5rem; }
    app-route-card { display: block; border-radius: 4px; }
    app-route-card:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    .section-title { font-family: var(--font-mono); font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-dim); margin: 0 0 0.25rem; }
  `]
})
export class RouteResultsComponent {
  constructor(public state: RouteStateService) {}
}
