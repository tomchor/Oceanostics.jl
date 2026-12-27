# Flow diagnostics

The `FlowDiagnostics` module provides a collection of commonly-used diagnostics for
characterizing the state of ocean and turbulent flows. These are not budget terms
from a specific governing equation but rather derived quantities that summarize
important flow properties at a glance.

The module includes:

- **Stability parameters**: the gradient Richardson number (``Ri``) comparing
  stratification to shear, useful for predicting shear instabilities (``Ri < 0.25``).
- **Rotation diagnostics**: the Rossby number (``Ro``), which measures relative
  vorticity against planetary vorticity and indicates whether flow dynamics are
  geostrophically balanced or ageostrophic.
- **Potential vorticity**: the Ertel PV (``\boldsymbol{\omega}_{\text{tot}} \cdot \nabla b``),
  a materially conserved quantity under adiabatic, inviscid conditions that is
  fundamental for understanding large-scale ocean dynamics. A thermal-wind-balance
  approximation and a directional decomposition are also provided.
- **Velocity gradient tensor diagnostics**: the full strain rate tensor ``S_{ij}``
  and its modulus (``\|S_{ij}\|``), the full vorticity tensor ``\Omega_{ij}`` and its
  modulus (``\|\Omega_{ij}\|``), and the ``Q``-criterion for vortex identification.
- **Isotropic kinetic energy dissipation rate**: ``2\nu S_{ij} S_{ij}`` for a closure whose viscosity
  is the same in every direction, from the velocities or from their perturbations about given means.
- **Stress tensor**: the (kinematic) stress tensor ``\tau_{ij} = u_i u_j``, the advective momentum
  flux, which gives the kinematic Reynolds stress when built from perturbation velocities.
- **Subfilter covariance**: the second moment ``\tau(a, b) = \overline{ab} - \bar a\,\bar b`` of
  two fields under a spatial filter, which gives the subfilter flux of a tracer or a component of
  the subfilter stress.
- **Mixed layer depth**: computed by scanning downward from the surface to find
  where buoyancy or density departs from the surface value by more than a
  user-specified threshold.
- **Bottom cell value**: extracts the value of any diagnostic at the bottommost
  active cell (respecting immersed boundaries).

## Example

```jldoctest flow_diag
julia> using Oceananigans, Oceanostics

julia> using Oceanostics: FlowDiagnostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; buoyancy=BuoyancyTracer(), tracers=:b, coriolis=FPlane(f=1e-4));

julia> Ri = FlowDiagnostics.GradientRichardsonNumber(model)
GradientRichardsonNumber KernelFunctionOperation at (Center, Center, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: richardson_number_ccf (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "Field", "Tuple")
└── computes: Richardson number  (∂b/∂z) / |∂u⃗ₕ/∂z|²

julia> Ro = FlowDiagnostics.RossbyNumber(model)
RossbyNumber KernelFunctionOperation at (Face, Face, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: rossby_number_fff (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "NamedTuple")
└── computes: Rossby number  ωᶻ/f

julia> EPV = FlowDiagnostics.ErtelPotentialVorticity(model)
ErtelPotentialVorticity KernelFunctionOperation at (Face, Face, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: ertel_potential_vorticity_fff (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "Field", "Int64", "Int64", "Float64")
└── computes: Ertel potential vorticity  ω⃗ₜₒₜ · ∇b

julia> S = FlowDiagnostics.StrainRateTensorModulus(model)
StrainRateTensorModulus KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: strain_rate_tensor_modulus_ccc (generic function with 1 method)
└── arguments: ("Field", "Field", "Field")
└── computes: strain-rate tensor modulus  √(SᵢⱼSᵢⱼ)
```

## Richardson number

The gradient Richardson number measures the ratio of stratification to shear:

```math
Ri = \frac{\partial b / \partial z}{|\partial \mathbf{u}_h / \partial z|^2}
```

where ``z`` is the true vertical (anti-parallel to gravity). Computed at `(Center, Center, Face)`.

```@docs
Oceanostics.FlowDiagnostics.GradientRichardsonNumber
```

## Rossby number

The Rossby number measures the ratio of relative vorticity to planetary vorticity
in the direction of the rotation axis:

```math
Ro = \frac{\omega^z}{f}
```

Computed at `(Face, Face, Face)`.

```@docs
Oceanostics.FlowDiagnostics.RossbyNumber
```

## Potential vorticity

### Ertel potential vorticity

The full Ertel potential vorticity:

```math
\text{EPV} = \boldsymbol{\omega}_{\text{tot}} \cdot \nabla b
```

where ``\boldsymbol{\omega}_{\text{tot}}`` is the absolute (relative + planetary) vorticity.
Computed at `(Face, Face, Face)`.

Passing `thermal_wind = true` to `ErtelPotentialVorticity` returns the simplified PV that assumes
thermal wind balance:

```math
\text{EPV} = (f + \omega^z)\,\partial_z b - f\left[(\partial_z U)^2 + (\partial_z V)^2\right]
```

The result is a subtype of both `ErtelPotentialVorticity` and `ThermalWindPotentialVorticity`, so
the thermal-wind variant can still be identified by type.

```@docs
Oceanostics.FlowDiagnostics.ErtelPotentialVorticity
Oceanostics.FlowDiagnostics.ThermalWindPotentialVorticity
```

### Directional Ertel potential vorticity

The contribution to the Ertel PV from a single user-specified direction.

```@docs
Oceanostics.FlowDiagnostics.DirectionalErtelPotentialVorticity
```

## Velocity gradient tensor diagnostics

### Strain rate tensor

The (symmetric) strain rate tensor, returned as a `NamedTuple` of its independent components. Each
component is a `KernelFunctionOperation` evaluated at its natural location on the staggered grid
(the diagonal components at `(Center, Center, Center)`; the off-diagonals at the edge locations
`(Face, Face, Center)`, `(Face, Center, Face)`, and `(Center, Face, Face)`). The `dims` keyword
selects a sub-dimensional tensor — component ``S_{ij}`` is included only when both ``i`` and ``j``
are in `dims` — so `dims=(1, 3)` returns the 2D strain rate tensor in the ``x``–``z`` plane
(``S_{11}``, ``S_{33}``, ``S_{13}``).

```math
S_{ij} = \tfrac{1}{2}(\partial_j u_i + \partial_i u_j)
```

```@docs
Oceanostics.FlowDiagnostics.StrainRateTensor
```

### Strain rate tensor modulus

```math
\|S_{ij}\| = \sqrt{S_{ij} S_{ij}}, \qquad S_{ij} = \tfrac{1}{2}(\partial_j u_i + \partial_i u_j)
```

```@docs
Oceanostics.FlowDiagnostics.StrainRateTensorModulus
```

### Vorticity tensor

The (antisymmetric) vorticity tensor, returned as a `NamedTuple` of its independent off-diagonal
components. Each component is a `KernelFunctionOperation` evaluated at its natural location on the
staggered grid — the edge locations `(Face, Face, Center)`, `(Face, Center, Face)`, and
`(Center, Face, Face)`. The diagonal vanishes (``\Omega_{ii} = 0``) and the lower triangle follows
from antisymmetry (``\Omega_{ji} = -\Omega_{ij}``). The `dims` keyword selects a sub-dimensional
tensor — component ``\Omega_{ij}`` is included only when both ``i`` and ``j`` are in `dims` — so
`dims=(1, 3)` returns just the ``x``–``z`` component ``\Omega_{13}``.

```math
\Omega_{ij} = \tfrac{1}{2}(\partial_j u_i - \partial_i u_j)
```

```@docs
Oceanostics.FlowDiagnostics.VorticityTensor
```

### Vorticity tensor modulus

```math
\|\Omega_{ij}\| = \sqrt{\Omega_{ij} \Omega_{ij}}, \qquad \Omega_{ij} = \tfrac{1}{2}(\partial_j u_i - \partial_i u_j)
```

```@docs
Oceanostics.FlowDiagnostics.VorticityTensorModulus
```

### Q-criterion

```math
Q = \tfrac{1}{2}(\Omega_{ij}\Omega_{ij} - S_{ij}S_{ij})
```

Used to identify vortices in fluid flow; positive values indicate vortex-dominated regions.

```@docs
Oceanostics.FlowDiagnostics.QVelocityGradientTensorInvariant
```

## Isotropic kinetic energy dissipation rate

The kinetic energy dissipation rate of a closure whose viscosity ``\nu``, molecular or eddy, is the
same in every direction:

```math
\varepsilon = 2 \nu S_{ij} S_{ij}
```

Computed at `(Center, Center, Center)`. Passing the means as `U`, `V` and `W` gives the rate of the
perturbations, ``2 \nu S'_{ij} S'_{ij}``. It does not in general close the kinetic energy budget,
whose dissipation term is
[`KineticEnergyEquation.DissipationRate`](@ref Oceanostics.KineticEnergyEquation.DissipationRate).

```@docs
Oceanostics.FlowDiagnostics.KineticEnergyIsotropicDissipationRate
```

## Stress tensor

The (symmetric, kinematic) stress tensor, returned as a `NamedTuple` of its independent components.
Each component is a `KernelFunctionOperation` evaluated at its natural location on the staggered grid
(the diagonal components at `(Center, Center, Center)`; the off-diagonals at the edge locations
`(Face, Face, Center)`, `(Face, Center, Face)`, and `(Center, Face, Face)`). The velocities are
interpolated to the target location before being multiplied. The `dims` keyword selects a
sub-dimensional tensor — component ``\tau_{ij}`` is included only when both ``i`` and ``j`` are in
`dims` — so `dims=(1, 3)` returns the 2D stress tensor in the ``x``–``z`` plane (``\tau_{11}``,
``\tau_{33}``, ``\tau_{13}``). Building it from perturbation velocities yields the kinematic
Reynolds stress tensor.

```math
\tau_{ij} = u_i u_j
```

```@docs
Oceanostics.FlowDiagnostics.StressTensor
```

## Subfilter covariance

The part of the product of two fields that their filtered counterparts cannot represent on their
own, for any [spatial filter](filters.md):

```math
\tau(a, b) = \overline{ab} - \bar a\,\bar b
```

With a velocity component and a tracer it is the subfilter tracer flux, which the
[Two-dimensional turbulence example](@ref two_d_turbulence_example) plots, and with two velocity
components it is a component of the subfilter stress.

```@docs
Oceanostics.FlowDiagnostics.subfilter_covariance
```

## Mixed layer depth

`MixedLayerDepth` returns, in each column, the ``z`` of the base of the mixed layer that a criterion
defines. `BuoyancyAnomalyCriterion` and `DensityAnomalyCriterion` put it where the buoyancy or the
density departs from its surface value by a threshold. `PotentialEnergyCriterion` puts it at the
depth ``h`` down to which an energy ``E`` would mix the column
([Reichl et al., 2022](https://doi.org/10.1029/2021JC018140)): the depth at which the
potential-energy anomaly of the layer above it,

```math
\phi(h) = \rho_r \int_{z_t - h}^{z_t} (b - \bar{b}) (z - z_t) \, \mathrm{d}z ,
```

reaches ``E``, where ``z_t`` is the top of the column, ``\bar{b}`` the mean buoyancy of the layer and
``\rho_r`` a reference density. The baroclinic adjustment example
[compares the three](@ref mixed_layer_depth_criteria).

```@docs
Oceanostics.FlowDiagnostics.MixedLayerDepth
Oceanostics.FlowDiagnostics.BuoyancyAnomalyCriterion
Oceanostics.FlowDiagnostics.DensityAnomalyCriterion
Oceanostics.FlowDiagnostics.PotentialEnergyCriterion
```

## Bottom cell value

```@docs
Oceanostics.FlowDiagnostics.BottomCellValue
```
