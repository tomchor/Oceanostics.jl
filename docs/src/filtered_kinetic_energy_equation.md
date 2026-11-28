# Filtered kinetic energy equation

The `FilteredKineticEnergyEquation` module provides diagnostics for the kinetic energy budget of the
filtered flow, in which a low-pass spatial filter ``\overline{(\,\cdot\,)}`` separates a
filtered from a subfilter scale. The section below derives that budget.

## Deriving the filtered-flow kinetic energy budget

Oceananigans' [`NonhydrostaticModel`](https://clima.github.io/OceananigansDocumentation/stable/physics/nonhydrostatic_model/)
evolves the velocity ``u_i`` with the momentum equation (here without the background-flow, surface-wave,
and forcing terms)

```math
\partial_t u_i = - u_j \, \partial_j u_i
                 - \epsilon_{ijk} \, f_j \, u_k
                 - \partial_i p
                 + b \, \hat g_i
                 - \partial_j \tau_{ij} ,
```

with Coriolis parameter ``f_i``, kinematic pressure ``p``, buoyancy ``b`` along the vertical ``\hat g_i``,
the permutation symbol ``\epsilon_{ijk}``, and the viscous momentum flux ``\tau_{ij}`` supplied by the
closure (minus the stress tensor, so ``\tau_{ij} = -2\nu S_{ij}`` for a constant viscosity). The velocity
components are ``(u_1, u_2, u_3) = (u, v, w)``, and the resolved viscous dissipation
``\varepsilon_k = -\partial_j u_i \, \tau_{ij}`` is what
[`KineticEnergyDissipationRate`](@ref Oceanostics.KineticEnergyEquation.DissipationRate) computes.
Incompressibility ``\partial_i u_i = 0`` lets us write advection in flux form,
``u_j \, \partial_j u_i = \partial_j (u_i u_j)``.

We can define the subfilter (residual) stress tensor
```math
\tau^r_{ij} = \overline{u_i u_j} - \bar u_i\,\bar u_j ,
```
and re-write the filtered momentum equation as:

```math
\partial_t \bar u_i = - \bar u_j \, \partial_j \bar u_i
                      - \partial_j \tau^r_{ij}
                      - \epsilon_{ijk} \, f_j \, \bar u_k
                      - \partial_i \bar p
                      + \bar b \, \hat g_i
                      - \partial_j \bar\tau_{ij} .
```

Multiplying by the filtered velocity ``\bar u_i`` gives the budget for the kinetic energy
of the filtered flow ``e_k^l = \tfrac{1}{2}\,\bar u_i\,\bar u_i`` ([`FilteredKineticEnergy`](@ref)).
Advection, pressure, and the two stress terms
each split into a transport divergence plus a local term; Coriolis does no work
(``\bar u_i\,\epsilon_{ijk}\,f_j\,\bar u_k = 0``), leaving

```math
\partial_t e_k^l + \partial_j J_j
    = \underbrace{\bar w\,\bar b}_{\text{buoyancy production}}
    - \underbrace{\Pi_k}_{\text{cross-scale flux}}
    - \underbrace{\varepsilon_k^l}_{\text{dissipation}} ,
```

where ``J_i`` collects the (advective, pressure, and stress) transport fluxes, which vanish when
integrated over a closed or periodic domain. The two local exchange terms are

```math
\Pi_k = -\tau^r_{ij}\,\bar S_{ij} ,
\qquad
\varepsilon_k^l = -\partial_j \bar u_i \, \bar\tau_{ij} ,
\qquad
\bar S_{ij} = \tfrac{1}{2}\left(\partial_j \bar u_i + \partial_i \bar u_j\right) .
```

The buoyancy production ``\bar w\,\bar b`` converts between filtered kinetic and potential energy.
With the pressure measured from the hydrostatic pressure of a reference profile instead of the
model's own, it becomes the ``\bar w \, \overline{b_r}`` of the
[Filtered available potential energy equation](@ref), the two differing by a divergence; that page
has the details.
``\Pi_k`` ([`KineticEnergyCrossScaleFlux`](@ref)) is the cross-scale kinetic energy flux:
the rate at which the filter transfers kinetic energy from the filtered to the subfilter scales, following
[Aluie et al. (2018)](https://doi.org/10.1175/JPO-D-17-0100.1). A positive ``\Pi_k`` denotes a forward
(downscale) transfer, and ``\bar S_{ij}`` is the strain rate tensor of the filtered velocity. The
subfilter stress ``\tau^r_{ij}`` itself is available as [`subfilter_stress_tensor`](@ref).

``\varepsilon_k^l`` ([`FilteredKineticEnergyDissipationRate`](@ref)) is the viscous dissipation
of the filtered flow: the filtered velocity gradient contracted with the *filtered* momentum flux
``\bar\tau_{ij}``. The flux is filtered, not recomputed from ``\bar u_i``:
``\overline{\tau_{ij}(u_i)}`` and ``\tau_{ij}(\bar u_i)`` agree only for a constant, uniform
viscosity. When ``\tau_{ij}`` is symmetric (as for an isotropic closure) the antisymmetric part of the gradient drops out
and the dissipation can be written with the strain rate, ``\varepsilon_k^l = -\bar\tau_{ij}\,\bar S_{ij}``,
reducing further to ``2\nu\,\bar S_{ij}\bar S_{ij}`` for a constant-viscosity closure.

These diagnostics take a `filter` argument: any callable mapping a field to its low-pass-filtered
counterpart, typically a [`GaussianFilter`](@ref) or [`BoxFilter`](@ref). The directions the
filter acts in (set inside `filter`) are independent of how each diagnostic contracts, so you can
filter horizontally and still contract the full 3D tensor. The cross-scale flux and the filtered
dissipation are budget terms and always sum every term of the model's budget. The stress tensor takes
a `dims` argument that selects its components.

## [Hydrostatic models](@id filtered_ke_hydrostatic)

A `HydrostaticFreeSurfaceModel` steps the momentum equations of ``u`` and ``v`` only and diagnoses ``w``
from continuity (see the [Kinetic energy equation](@ref)). Filtering those two equations and contracting
them with ``\bar u`` and ``\bar v`` gives the same budget with ``i = 1, 2`` and ``j = 1, 2, 3`` in every
sum: the filtered kinetic energy is ``e_k^l = \tfrac{1}{2}(\bar u^2 + \bar v^2)``, the dissipation
``\varepsilon_k^l = -\partial_j \bar u_i \, \bar\tau_{ij}`` has no ``w`` row, and the cross-scale flux is

```math
\Pi_k = -\tau^r_{ij} \, \partial_j \bar u_i
      = -\left(\tau^r_{11} \bar S_{11} + \tau^r_{22} \bar S_{22} + 2 \tau^r_{12} \bar S_{12}\right)
        - \left(\tau^r_{13} \, \partial_z \bar u + \tau^r_{23} \, \partial_z \bar v\right) ,
\qquad i = 1, 2 , \quad j = 1, 2, 3 .
```

The last two terms are the vertical advection of horizontal momentum across scales. They take the
place of the ``\bar S_{13}`` and ``\bar S_{23}`` terms of the nonhydrostatic flux, whose
``\partial_x \bar w`` and ``\partial_y \bar w`` parts belong to the ``w`` row.
[`KineticEnergyCrossScaleFlux`](@ref) computes this form on a hydrostatic model. With a filter that
acts in the horizontal directions, which commutes with ``\partial_z``, the work of the filtered
hydrostatic pressure anomaly splits into a transport term and the buoyancy production
``\bar w \, \bar b``, as on the [Kinetic energy equation](@ref) page. The convenience methods that
take `σ` filter in all three directions by default, so on a hydrostatic model build a horizontal
filter, such as `GaussianFilter(; dims = (1, 2), σ)`, and pass the same one to each diagnostic. The
diagnostics on this page and on the [Subfilter kinetic energy equation](@ref) page all follow this
convention on a hydrostatic model.

!!! note "Where the vertical terms are multiplied"
    Every term of ``\Pi_k`` is returned at cell centres, and getting there takes an interpolation and
    a multiplication. The terms of the symmetric contraction, on both model types, interpolate each
    factor to the centre and then multiply. The two vertical terms of the hydrostatic flux multiply
    first, at the points where ``\tau^r_{13}`` and ``\tau^r_{23}`` live, which is where the model forms
    the vertical flux of ``u`` and ``v``, and then interpolate the product to the centre. With
    ``\langle \cdot \rangle`` the average over the four points around a centre and ``g`` for
    ``\partial_z \bar u`` or ``\partial_z \bar v``, the two orders differ by a covariance across one cell,

    ```math
    \langle \tau^r g \rangle - \langle \tau^r \rangle \langle g \rangle
        = \big\langle (\tau^r - \langle \tau^r \rangle) (g - \langle g \rangle) \big\rangle ,
    ```

    which vanishes where both fields are smooth on the grid and grows toward the grid scale. Both
    orders are second-order accurate, but the hydrostatic flux is not exactly the nonhydrostatic one
    minus its ``w`` row. The vertical terms multiply first because that order stayed within about 4% of
    the model's own vertical exchange in
    [issue #342](https://github.com/tomchor/Oceanostics.jl/issues/342), where a centred form undershot
    it in under-resolved flow.

## Example

```jldoctest
using Oceananigans, Oceanostics

grid = RectilinearGrid(size=(16, 16, 16), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
model = NonhydrostaticModel(grid; closure=ScalarDiffusivity(ν=1e-4))

ℓ = 0.2  # Gaussian filter scale (full width at half maximum) in all three directions
filter = GaussianFilter(; dims=(1, 2, 3), σ=ℓ / (2√(2log(2))), boundary=(left=0, right=0))

τ   = subfilter_stress_tensor(model, filter)                 # the subfilter stress tensor components
Πₖ  = KineticEnergyCrossScaleFlux(model, filter)             # the cross-scale KE flux, at (Center, Center, Center)
εₖˡ = FilteredKineticEnergyDissipationRate(model, filter)    # dissipation of the filtered flow

# equivalently, the convenience methods build the Gaussian filter from σ for you:
εₖˡ = FilteredKineticEnergyDissipationRate(model; σ=ℓ / (2√(2log(2))), boundary=(left=0, right=0))

# output

FilteredKineticEnergyDissipationRate KernelFunctionOperation at (Center, Center, Center)
├── grid: 16×16×16 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: filtered_dissipation_rate_ccc (generic function with 1 method)
└── arguments: ("NamedTuple", "NamedTuple")
└── computes: filtered kinetic energy dissipation rate  -∂ⱼūᵢ·τ̄ᵢⱼ
```

## Filtered kinetic energy

```@docs
Oceanostics.FilteredKineticEnergyEquation.FilteredKineticEnergy
```

## Subfilter-scale stress tensor

```@docs
Oceanostics.FilteredKineticEnergyEquation.subfilter_stress_tensor
```

## Cross-scale kinetic energy flux

```@docs
Oceanostics.FilteredKineticEnergyEquation.KineticEnergyCrossScaleFlux
```

## Filtered kinetic energy dissipation

```@docs
Oceanostics.FilteredKineticEnergyEquation.FilteredKineticEnergyDissipationRate
```
