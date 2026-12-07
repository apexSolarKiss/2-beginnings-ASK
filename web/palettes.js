'use strict';

// Two beginnings owns the exact role assignments. Colors are drawn from
// vendor/art-palettes.json (ASK emphasis + its shared muted-purple base).
window.BASIN_PALETTES = Object.freeze({
  version: 1,
  mappings: Object.freeze([
    {id: 'violet-lavender', plus: '#AA40FF', minus: '#BFB3D4', plusName: 'Violet', minusName: 'Muted lavender'},
    {id: 'magenta-plum', plus: '#FF00FF', minus: '#8B79A2', plusName: 'Magenta', minusName: 'Muted plum'},
    {id: 'cyan-plum', plus: '#00BEFF', minus: '#8B79A2', plusName: 'Cyan', minusName: 'Muted plum'},
    {id: 'violet-cyan', plus: '#AA40FF', minus: '#00BEFF', plusName: 'Violet', minusName: 'Cyan'}
  ].map(mapping => Object.freeze(mapping)))
});
