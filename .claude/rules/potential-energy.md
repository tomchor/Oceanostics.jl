---
paths:
  - "src/PotentialEnergyEquation.jl"
  - "src/BackgroundPotentialEnergyEquation.jl"
  - "src/AvailablePotentialEnergyEquation.jl"
  - "src/FilteredAvailablePotentialEnergyEquation.jl"
  - "src/SubFilterAvailablePotentialEnergyEquation.jl"
  - "test/test_pe_diagnostics.jl"
  - "test/test_ape_diagnostics.jl"
  - "test/test_filtered_ape_diagnostics.jl"
  - "test/test_subfilter_ape_diagnostics.jl"
  - "docs/src/*potential_energy_equation.md"
  - "docs/src/validation/reference_state.md"
  - "docs/examples/baroclinic_adjustment.jl"
  - "docs/examples/kelvin_helmholtz.jl"
  - "docs/examples/lock_release.jl"
---
# Potential, background and available potential energy

## Budget terms
A term that weights buoyancy by `z` or sorts along it needs `BuoyancyTracer` and a `NegativeZDirection` gravity; check both at construction with `validate_buoyancy_is_a_tracer` and `validate_gravity_is_z_aligned`.
`DiffusiveVerticalBuoyancyFlux` and `PotentialToKineticEnergyConversion` skip the gravity check on purpose, since neither depends on the direction of gravity.
Every `(model, z✶)` method calls `validate_gravity_is_z_aligned` itself, because a `z✶` built from a bare `Field` carries no model for `reference_height` to check; `test_tilted_gravity_is_rejected` pins each one.
A `BackgroundField` buoyancy adds `-z∂ⱼ(uⱼB)`, which has no diagnostic yet, so the `-z ×` split closes only without one; `Tendency` still includes it, since it comes off the model's own kernel.
On a `HydrostaticFreeSurfaceModel`, `Tendency` and the advection defaults take `model.velocities`, although the model advects tracers with `model.transport_velocities` (barotropically corrected, zero before the first step); keep both on the same flow or the split stops closing (#310).
`Tendency` and `BuoyancyDiffusion` go through `∇_dot_qᶜ`, which under a `VerticallyImplicitTimeDiscretization` drops the interior vertical flux the implicit step applies, while `Diffusion` and `Φ` keep it, so `BuoyancyDiffusion = Diffusion + Φ` and `∫BuoyancyDiffusion = ∫Φ` hold for explicit closures only (#310).
The exact `-z ×` split and the two integral identities are tested only in `test/test_pe_diagnostics.jl`; `baroclinic_adjustment.jl` closes the integrated budgets of `eₖ` and `eₚ` on a `HydrostaticFreeSurfaceModel` with the conversions and never exercises the `-z ×` terms.
The free surface's `η` is a `Field` windowed to the top face, so a kernel gets it through `SurfaceDisplacement` (in `src/Oceanostics.jl`), since a windowed `Field` handed to a `KernelFunctionOperation` directly narrows the operation's indices to that face and `Field(op)` fails on the intersection.
Keep `baroclinic_adjustment.jl` a double front: a single Eady front needs a uniform background gradient, which makes `∫eₚ dV` infinite (#279).
In baroclinic adjustment the free surface's share of the energy scales as `N²H/g`, a tenth of a percent in `baroclinic_adjustment.jl`, and that ratio is `H/h_s` times the surface's displacement relative to the depth, with `h_s = Δb/N²`, so a reduced gravity or a deeper, more stratified channel raises it only to a few percent before `η ≪ H` fails; part of the integrated work of the surface pressure is the surface relaxing as horizontal diffusion widens the balanced fronts, while pointwise that work is several times `wb` (#337).
The initial `η` of `baroclinic_adjustment.jl` cancels the gradient of the hydrostatic anomaly at the bottom, where the bottom-referenced velocity vanishes, with `H + Δz/2` for the full top cell Oceananigans integrates the anomaly over; half of it, the depth-mean jet alone, sets off barotropic waves that swamp the free-surface budget (#337).

## Reference state
`reference_height` returns a `Field` over a `SortedReferenceState` that `compute!` rebuilds, the way `Scan` backs `Integral`; sorting couples every cell to every other, so it cannot be a `KernelFunctionOperation`.
No method runs on an `ImmersedBoundaryGrid`, and `HeavisideIntegral` is the only method that accepts a stretched grid (`validate_grid_for_method`).
Profile arrays live on the field's architecture: set one element with a one-element broadcast (`@views f[1:1] .= x`) and check order with `is_nondecreasing`, never `setindex!` or `issorted`, which are scalar indexing on a GPU (#296).
Read b✶(z) through `reference_buoyancy_at_height(z✶)`, which reuses the sort behind `z✶`, so b✶(z) stays the derivative of the `Ψ` that eₐ integrates rather than a second reconstruction.
A diagnostic that is a map on the model grid (Υ, bᵣ, wbᵣ, εₐ) rejects `VerticalSort` through `validate_reference_height_grid` and defaults to `HeavisideIntegral`.
`AvailablePotentialToKineticEnergyConversion` (wbᵣ) forms its product on the same face as `PotentialToKineticEnergyConversion` (wb), which is what makes wb = wbᵣ + wb✶ hold cell by cell; keep a new conversion on that discretization.
In an LES with a centered scheme the APE and BPE budgets close only as far as the closure keeps the buoyancy free of grid-scale ripples, which the sorted reference state counts as available energy: `kelvin_helmholtz.jl` closes them to 5% and 7% with `SmagorinskyLilly(C=0.2, Cb=0, Pr=1/3)` and to 20% and 50% with the default coefficients, on a finer grid as well (#354).

## Filtered and subfilter APE
The filtered and subfilter APE diagnostics cover horizontal filters only (#318), so their docs and tests describe that case alone, with no text on how a filter with vertical extent would be supported; the formulas are those of arXiv:2605.15879 §2.5.
The notation holds only for a horizontal filter: `b̄ᵣ = b̄ − b✶(z)` for the filtered anomaly, `τ(w, bᵣ)` for the subfilter conversion and `eₐˡ = eₐ(b̄, z)` against the unfiltered profile all rely on `b✶(z)` passing through the filter unchanged, so none of it carries over to a filter with vertical extent.
The filtered buoyancy is looked up in a profile it did not produce, so `method` must be a `ProfileLookup`; `shared_profile_lookup` turns the default into a `VerticalSort` column of the model's buoyancy.
Build `z✶` and `z✶ˡ` against one lookup (`filtered_buoyancy_and_lookup`, `subfilter_reference_heights`); with two lookups `filter(eₐ) − eₐˡ` is a difference of unrelated quantities, not a decomposition.
The filtered anomaly `b̄ᵣ = filter(bᵣ)` is formed as `b̄ − b✶(z)`, which is −∂eₐˡ/∂z and equals it for a horizontal filter since `b✶` depends on z alone, so `τ(w, bᵣ) = filter(wbᵣ) − w̄ b̄ᵣ` is the plain subfilter covariance and reduces to `τ(w, b)`; both halves share one `b✶(z)` and one kernel so the split holds on one discretization.
`eₐˢ ≥ 0` holds pointwise only for a filter that averages at fixed z (Jensen), so every filtered and subfilter APE constructor calls `validate_filter_is_horizontal` before any `Field` is computed, on the filter itself (probed by `mixes_vertical_levels`, which recognizes any filter) and on a prebuilt `z✶ˡ` or `upsilon` (walked by `filtered_dims`, which recognizes only `BoxFilter` and `GaussianFilter`).
