// LAYER: Component — City/Start Location Selector
// PURPOSE: Dropdown for the 3 pre-seeded cities, plus a "Drop custom pin" mode
//          that shows the Leaflet map for location picking. On custom selection,
//          calls requestGraph() and transitions to the map-building-banner state.

import { Component, OnInit, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouteApiService, PresetCity } from '../../../core/services/route-api.service';
import { RouteStateService, ActiveCity } from '../../../core/services/route-state.service';

const CITY_DISPLAY_NAMES: Record<string, string> = {
  iowa_city: 'Iowa City, IA',
  madison: 'Madison, WI',
  des_moines: 'Des Moines, IA',
};

@Component({
  selector: 'app-city-selector',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="city-panel">
      <label class="label">Start Location</label>
      <div class="city-grid">
        <button
          *ngFor="let city of presets()"
          class="city-btn"
          [class.active]="activeKey() === city.city_key"
          [class.building]="city.status === 'building'"
          (click)="selectPreset(city)"
          [id]="'city-' + city.name"
          [disabled]="city.status === 'building'"
        >
          <span class="city-name">{{ displayName(city.name) }}</span>
          <span class="city-status" *ngIf="city.status !== 'ready'">building</span>
        </button>

        <button
          class="city-btn custom-btn"
          [class.active]="customMode()"
          (click)="toggleCustomMode()"
          id="city-custom-pin"
        >
          <span class="city-name">Custom Pin</span>
        </button>
      </div>

      <div class="custom-inputs" *ngIf="customMode()">
        <input
          id="custom-lat-input"
          type="number" placeholder="Latitude" step="0.0001"
          class="coord-input" [ngModel]="customLat()" (ngModelChange)="customLat.set($event)"
        >
        <input
          id="custom-lng-input"
          type="number" placeholder="Longitude" step="0.0001"
          class="coord-input" [ngModel]="customLng()" (ngModelChange)="customLng.set($event)"
        >
        <button class="set-btn" (click)="setCustomPin()" id="set-custom-pin-btn">Set Location</button>
        <p class="hint">Tip: right-click anywhere on Google Maps to copy coordinates.</p>
      </div>

      <p class="error" *ngIf="error()">{{ error() }}</p>
    </div>
  `,
  styles: [`
    .city-panel { display: flex; flex-direction: column; gap: 0.5rem; }
    .label { font-family: var(--font-mono); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-dim); }
    .city-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem; }
    .city-btn {
      display: flex; align-items: center; gap: 0.375rem;
      background: var(--bg-surface); border: 1px solid var(--border);
      border-radius: 3px; color: var(--text-muted); padding: 0.5rem 0.625rem; font-size: 0.78rem;
      font-family: var(--font-primary);
      cursor: pointer; transition: all 0.15s; text-align: left;
    }
    .city-btn:hover:not(:disabled) { background: var(--surface-hover); color: var(--text-secondary); }
    .city-btn.active { background: var(--surface-active); border-color: var(--surface-active-border); color: var(--accent); font-weight: 600; }
    .city-btn.building { opacity: 0.6; cursor: wait; }
    .city-btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .city-name { flex: 1; }
    .city-status { font-size: 0.65rem; color: var(--text-dim); font-style: italic; }
    .custom-btn { grid-column: 1 / -1; }

    .custom-inputs { display: flex; flex-direction: column; gap: 0.375rem; }
    .coord-input {
      width: 100%; padding: 0.5rem 0.75rem;
      background: var(--bg-surface); border: 1px solid var(--border);
      border-radius: 3px; color: var(--text-primary); font-size: 0.85rem;
      font-family: var(--font-mono);
    }
    .coord-input:focus { outline: none; border-color: var(--accent); }
    .set-btn {
      padding: 0.5rem; background: var(--surface-active); border: 1px solid var(--surface-active-border);
      border-radius: 3px; color: var(--accent); font-size: 0.82rem; font-weight: 600;
      font-family: var(--font-primary); cursor: pointer;
    }
    .hint { font-size: 0.7rem; color: var(--text-dim); margin: 0; }
    .error { font-size: 0.75rem; color: var(--danger, #8a3626); margin: 0; }
  `]
})
export class CitySelectorComponent implements OnInit {
  presets = signal<PresetCity[]>([]);
  activeKey = signal('');
  customMode = signal(false);
  customLat = signal(41.6543);
  customLng = signal(-91.5267);
  error = signal('');

  constructor(private api: RouteApiService, public state: RouteStateService) {}

  ngOnInit(): void {
    this.api.getPresetCities().subscribe({
      next: cities => {
        this.presets.set(cities);
        // Auto-select Iowa City if ready
        const iowa = cities.find(c => c.name === 'iowa_city' && c.status === 'ready');
        if (iowa) this.selectPreset(iowa);
      },
      error: () => this.error.set('Could not load cities. Refresh to try again.'),
    });
  }

  selectPreset(city: PresetCity): void {
    this.activeKey.set(city.city_key);
    this.customMode.set(false);
    this.state.setActiveCity({
      lat: city.lat,
      lng: city.lng,
      city_key: city.city_key,
      display_name: this.displayName(city.name),
    });
  }

  toggleCustomMode(): void {
    this.customMode.update(on => !on);
    if (this.customMode()) this.activeKey.set('');
  }

  setCustomPin(): void {
    const lat = this.customLat();
    const lng = this.customLng();
    // 0 is a valid coordinate; only reject empty/non-numeric input.
    if (lat == null || lng == null || Number.isNaN(lat) || Number.isNaN(lng)) return;

    // Request graph build and start polling
    this.error.set('');
    this.api.requestGraph(lat, lng).subscribe({
      next: ({ city_key }) => {
        this.activeKey.set(city_key);
        this.state.setActiveCity({
          lat,
          lng,
          city_key,
          display_name: `${lat.toFixed(3)}, ${lng.toFixed(3)}`,
        });
        this.state.setGraphBuilding(true);
        this.customMode.set(false);
      },
      error: () => this.error.set('Could not start building a map for that location. Check the coordinates and try again.'),
    });
  }

  displayName(name: string): string {
    return CITY_DISPLAY_NAMES[name] ?? name;
  }
}
