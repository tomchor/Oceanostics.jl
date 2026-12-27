module FlowDiagnostics
using DocStringExtensions
using DocStringExtensions: MethodSignatures

export GradientRichardsonNumber, RossbyNumber
export ErtelPotentialVorticity, ThermalWindPotentialVorticity, DirectionalErtelPotentialVorticity
export StrainRateTensor, StrainRateTensorModulus, VorticityTensor, VorticityTensorModulus, Q, QVelocityGradientTensorInvariant
export KineticEnergyIsotropicDissipationRate
export StressTensor
export subfilter_covariance
export MixedLayerDepth, BuoyancyAnomalyCriterion, DensityAnomalyCriterion, PotentialEnergyCriterion
export BottomCellValue

using Oceanostics: validate_location,
                   validate_dissipative_closure,
                   add_background_fields,
                   get_coriolis_frequency_components,
                   CustomKFO,
                   _νᶜᶜᶜ

import Oceananigans # so `Oceananigans.defaults.gravitational_acceleration` resolves in default kwargs/fields below
using Oceananigans: NonhydrostaticModel, FPlane, BuoyancyTracer, location, Field, fields
using Oceananigans.Fields: ZeroField
using Oceananigans.BuoyancyFormulations: SeawaterBuoyancy, buoyancy_perturbationᶜᶜᶜ, get_temperature_and_salinity, θ_and_sᴬ
using Oceananigans.Operators
using Oceananigans.AbstractOperations
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Models: buoyancy_operation
using Oceananigans.Grids: AbstractGrid, Center, Face, NegativeZDirection, ZDirection, znode, bottommost_active_node, inactive_cell

using SeawaterPolynomials: BoussinesqEquationOfState, ρ′

using ..PotentialEnergyEquation: BoussinesqSeawaterBuoyancy

#+++ Richardson number
"""
Derivative of a velocity component along the true vertical given by `vertical_dir`, at
`(Center, Center, Face)`.
"""
@inline function ∂ẑ_û_ccf(i, j, k, grid, û, vertical_dir)
    ∂xû = ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶜᶜᶜ, û)   # F, C, C  → C, C, C → C, C, F
    ∂yû = ℑxyzᶜᶜᶠ(i, j, k, grid, ∂yᶠᶠᶜ, û) # F, C, C  → F, F, C → C, C, F
    ∂zû = ℑxᶜᵃᵃ(i, j, k, grid, ∂zᶠᶜᶠ, û)   # F, C, C  → F, C, F → C, C, F
    return ∂xû * vertical_dir[1] + ∂yû * vertical_dir[2] + ∂zû * vertical_dir[3]
end

@inline function ∂ẑ_v̂_ccf(i, j, k, grid, v̂, vertical_dir)
    ∂xv̂ = ℑxyzᶜᶜᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v̂) # C, F, C  → F, F, C → C, C, F
    ∂yv̂ = ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶜᶜᶜ, v̂)   # C, F, C  → C, C, C → C, C, F
    ∂zv̂ = ℑyᵃᶜᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v̂)   # C, F, C  → C, F, F → C, C, F
    return ∂xv̂ * vertical_dir[1] + ∂yv̂ * vertical_dir[2] + ∂zv̂ * vertical_dir[3]
end

@inline function ∂ẑ_ŵ_ccf(i, j, k, grid, ŵ, vertical_dir)
    ∂xŵ = ℑxᶜᵃᵃ(i, j, k, grid, ∂xᶠᶜᶠ, ŵ) # C, C, F  → F, C, F → C, C, F
    ∂yŵ = ℑyᵃᶜᵃ(i, j, k, grid, ∂yᶜᶠᶠ, ŵ) # C, C, F  → C, F, F → C, C, F
    ∂zŵ = ℑzᵃᵃᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ŵ) # C, C, F  → C, C, C → C, C, F
    return ∂xŵ * vertical_dir[1] + ∂yŵ * vertical_dir[2] + ∂zŵ * vertical_dir[3]
end

"""
    $(SIGNATURES)

Return the squared vertical shear of the (true) horizontal velocity, ``|∂u⃗ₕ/∂ẑ|²``, at
`(Center, Center, Face)`. The shear vector is formed before the norm is taken: ``∂|u⃗ₕ|/∂ẑ`` is a
different quantity whenever the shear turns with height.
"""
@inline function shear_squared_ccf(i, j, k, grid, û, v̂, ŵ, vertical_dir)
    sˣ = ∂ẑ_û_ccf(i, j, k, grid, û, vertical_dir)
    sʸ = ∂ẑ_v̂_ccf(i, j, k, grid, v̂, vertical_dir)
    sᶻ = ∂ẑ_ŵ_ccf(i, j, k, grid, ŵ, vertical_dir)
    sᵛ = sˣ * vertical_dir[1] + sʸ * vertical_dir[2] + sᶻ * vertical_dir[3]
    return max(zero(grid), sˣ^2 + sʸ^2 + sᶻ^2 - sᵛ^2) # clamp at 0: roundoff can make the difference slightly negative
end

@inline function richardson_number_ccf(i, j, k, grid, û, v̂, ŵ, b, vertical_dir)

    dbdx̂ = ℑxzᶜᵃᶠ(i, j, k, grid, ∂xᶠᶜᶜ, b) # C, C, C  → F, C, C → C, C, F
    dbdŷ = ℑyzᵃᶜᶠ(i, j, k, grid, ∂yᶜᶠᶜ, b) # C, C, C  → C, F, C → C, C, F
    dbdẑ = ∂zᶜᶜᶠ(i, j, k, grid, b) # C, C, C  → C, C, F
    dbdz = dbdx̂ * vertical_dir[1] + dbdŷ * vertical_dir[2] + dbdẑ * vertical_dir[3]

    return dbdz / shear_squared_ccf(i, j, k, grid, û, v̂, ŵ, vertical_dir)
end

const GradientRichardsonNumber = CustomKFO{<:typeof(richardson_number_ccf)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the gradient Richardson number as

```
    Ri = (∂b/∂z) / (|∂u⃗ₕ/∂z|²)
```

where `z` is the true vertical direction (ie anti-parallel to gravity) and the denominator is the
squared norm of the shear *vector*, which for a `NegativeZDirection` gravity is
`(∂u/∂z)² + (∂v/∂z)²`.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; buoyancy=BuoyancyTracer(), tracers=:b);

julia> Ri = GradientRichardsonNumber(model)
GradientRichardsonNumber KernelFunctionOperation at (Center, Center, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: richardson_number_ccf (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "Field", "Tuple")
└── computes: Richardson number  (∂b/∂z) / |∂u⃗ₕ/∂z|²
```
"""
function GradientRichardsonNumber(model; loc = (Center, Center, Face))
    validate_location(loc, "GradientRichardsonNumber", (Center, Center, Face))
    return GradientRichardsonNumber(model, model.velocities..., buoyancy_operation(model); loc)
end

function GradientRichardsonNumber(model, u, v, w, b; loc = (Center, Center, Face))
    validate_location(loc, "GradientRichardsonNumber", (Center, Center, Face))

    if model.buoyancy.gravity_unit_vector isa NegativeZDirection
        true_vertical_direction = (0, 0, 1)
    elseif model.buoyancy.gravity_unit_vector isa ZDirection
        true_vertical_direction = (0, 0, -1)
    else
        true_vertical_direction = .-model.buoyancy.gravity_unit_vector
    end
    return GradientRichardsonNumber(model, u, v, w, b, true_vertical_direction; loc = (Center, Center, Face))
end

function GradientRichardsonNumber(model, u, v, w, b, true_vertical_direction; loc = (Center, Center, Face))
    validate_location(loc, "GradientRichardsonNumber", (Center, Center, Face))
    return KernelFunctionOperation{Center, Center, Face}(richardson_number_ccf, model.grid,
                                                         u, v, w, b, true_vertical_direction)
end
#---

#+++ Rossby number
@inline function rossby_number_fff(i, j, k, grid, u, v, w, params)
    dwdy =  ℑxᶠᵃᵃ(i, j, k, grid, ∂yᶜᶠᶠ, w) # C, C, F  → C, F, F  → F, F, F
    dvdz =  ℑxᶠᵃᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v) # C, F, C  → C, F, F  → F, F, F
    ω_x = (dwdy + params.dWdy_bg) - (dvdz + params.dVdz_bg)

    dudz =  ℑyᵃᶠᵃ(i, j, k, grid, ∂zᶠᶜᶠ, u) # F, C, C  → F, C, F → F, F, F
    dwdx =  ℑyᵃᶠᵃ(i, j, k, grid, ∂xᶠᶜᶠ, w) # C, C, F  → F, C, F → F, F, F
    ω_y = (dudz + params.dUdz_bg) - (dwdx + params.dWdx_bg)

    dvdx =  ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v) # C, F, C  → F, F, C → F, F, F
    dudy =  ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u) # F, C, C  → F, F, C → F, F, F
    ω_z = (dvdx + params.dVdx_bg) - (dudy + params.dUdy_bg)

    return (ω_x*params.fx + ω_y*params.fy + ω_z*params.fz)/(params.fx^2 + params.fy^2 + params.fz^2)
end

const RossbyNumber = CustomKFO{<:typeof(rossby_number_fff)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the Rossby number using the vorticity in the rotation axis direction according
to `model.coriolis`. Rossby number is defined as

```
    Ro = ωᶻ / f
```
where ωᶻ is the vorticity in the Coriolis axis of rotation and `f` is the Coriolis rotation frequency.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; coriolis=FPlane(f=1e-4));

julia> Ro = RossbyNumber(model)
RossbyNumber KernelFunctionOperation at (Face, Face, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: rossby_number_fff (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "NamedTuple")
└── computes: Rossby number  ωᶻ/f
```
"""
function RossbyNumber(model; loc = (Face, Face, Face), add_background = true,
                      dWdy_bg=0, dVdz_bg=0,
                      dUdz_bg=0, dWdx_bg=0,
                      dUdy_bg=0, dVdx_bg=0)
    validate_location(loc, "RossbyNumber", (Face, Face, Face))

    if (model isa NonhydrostaticModel) & add_background
        full_fields = add_background_fields(model)
        u, v, w = full_fields.u, full_fields.v, full_fields.w
    else
        u, v, w = model.velocities
    end

    return RossbyNumber(model, u, v, w, model.coriolis; loc,
                        dWdy_bg, dVdz_bg, dUdz_bg, dWdx_bg, dUdy_bg, dVdx_bg)
end

function RossbyNumber(model, u, v, w, coriolis; loc = (Face, Face, Face),
                      dWdy_bg=0, dVdz_bg=0,
                      dUdz_bg=0, dWdx_bg=0,
                      dUdy_bg=0, dVdx_bg=0)
    validate_location(loc, "RossbyNumber", (Face, Face, Face))

    fx, fy, fz = get_coriolis_frequency_components(coriolis)

    parameters = (; fx, fy, fz, dWdy_bg, dVdz_bg, dUdz_bg, dWdx_bg, dUdy_bg, dVdx_bg)
    return KernelFunctionOperation{Face, Face, Face}(rossby_number_fff, model.grid,
                                                     u, v, w, parameters)
end
#---

#+++ Potential vorticity
@inline function potential_vorticity_in_thermal_wind_fff(i, j, k, grid, u, v, b, f)

    dVdx =  ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v) # F, F, C → F, F, F
    dUdy =  ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u) # F, F, C → F, F, F
    dbdz = ℑxyᶠᶠᵃ(i, j, k, grid, ∂zᶜᶜᶠ, b) # C, C, F → F, F, F

    pv_barot = (f + dVdx - dUdy) * dbdz

    dUdz = ℑyᵃᶠᵃ(i, j, k, grid, ∂zᶠᶜᶠ, u) # F, C, F → F, F, F
    dVdz = ℑxᶠᵃᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v) # C, F, F → F, F, F

    pv_baroc = -f * (dUdz^2 + dVdz^2)

    return pv_barot + pv_baroc
end

@inline function ertel_potential_vorticity_fff(i, j, k, grid, u, v, w, b, fx, fy, fz)
    dWdy =  ℑxᶠᵃᵃ(i, j, k, grid, ∂yᶜᶠᶠ, w) # C, C, F  → C, F, F  → F, F, F
    dVdz =  ℑxᶠᵃᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v) # C, F, C  → C, F, F  → F, F, F
    dbdx = ℑyzᵃᶠᶠ(i, j, k, grid, ∂xᶠᶜᶜ, b) # C, C, C  → F, C, C  → F, F, F
    pv_x = (fx + dWdy - dVdz) * dbdx # F, F, F

    dUdz =  ℑyᵃᶠᵃ(i, j, k, grid, ∂zᶠᶜᶠ, u) # F, C, C  → F, C, F → F, F, F
    dWdx =  ℑyᵃᶠᵃ(i, j, k, grid, ∂xᶠᶜᶠ, w) # C, C, F  → F, C, F → F, F, F
    dbdy = ℑxzᶠᵃᶠ(i, j, k, grid, ∂yᶜᶠᶜ, b) # C, C, C  → C, F, C → F, F, F
    pv_y = (fy + dUdz - dWdx) * dbdy # F, F, F

    dVdx =  ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v) # C, F, C  → F, F, C → F, F, F
    dUdy =  ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u) # F, C, C  → F, F, C → F, F, F
    dbdz = ℑxyᶠᶠᵃ(i, j, k, grid, ∂zᶜᶜᶠ, b) # C, C, C  → C, C, F → F, F, F
    pv_z = (fz + dVdx - dUdy) * dbdz

    return pv_x + pv_y + pv_z
end

"""
    ThermalWindPotentialVorticity

Narrower type alias matching only the thermal-wind variant of
[`ErtelPotentialVorticity`](@ref). Useful for identifying or dispatching on the
thermal-wind variant via `isa`. Construct via
`ErtelPotentialVorticity(model; thermal_wind = true)`.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; coriolis=FPlane(f=1e-4), buoyancy=BuoyancyTracer(), tracers=:b);

julia> PV = ErtelPotentialVorticity(model; thermal_wind = true);

julia> PV isa ThermalWindPotentialVorticity
true

julia> PV isa ErtelPotentialVorticity
true
```
"""
const ThermalWindPotentialVorticity = CustomKFO{<:typeof(potential_vorticity_in_thermal_wind_fff)}

const ErtelPotentialVorticity = CustomKFO{<:Union{typeof(ertel_potential_vorticity_fff),
                                                  typeof(potential_vorticity_in_thermal_wind_fff)}}

"""
    $(MethodSignatures(; defaults = true))

Calculate the Ertel Potential Vorticty for `model`, where the characteristics of
the Coriolis rotation are taken from `model.coriolis`. The Ertel Potential Vorticity
is defined as

    EPV = ωₜₒₜ ⋅ ∇b

where ωₜₒₜ is the total (relative + planetary) vorticity vector, `b` is the buoyancy and ∇ is the gradient
operator.

If `thermal_wind = true`, the thermal-wind approximation is used instead, giving

```
    EPV = (f + ωᶻ) ∂b/∂z - f ((∂U/∂z)² + (∂V/∂z)²)
```

where `f` is the (vertical component of the) Coriolis frequency, `ωᶻ` is the vertical relative vorticity,
and `∂U/∂z`, `∂V/∂z` comprise the thermal wind shear. The returned object is an instance of both
`ErtelPotentialVorticity` and `ThermalWindPotentialVorticity`, so the thermal-wind variant can be
identified separately.

```jldoctest
julia> using Oceananigans

julia> grid = RectilinearGrid(topology = (Flat, Flat, Bounded), size = 4, extent = 1);

julia> N² = 1e-6;

julia> b_bcs = FieldBoundaryConditions(top=GradientBoundaryCondition(N²));

julia> model = NonhydrostaticModel(grid; coriolis=FPlane(f=1e-4), buoyancy=BuoyancyTracer(), tracers=:b, boundary_conditions=(; b=b_bcs));

julia> stratification(z) = N² * z;

julia> set!(model, b=stratification)

julia> using Oceanostics: ErtelPotentialVorticity

julia> EPV = ErtelPotentialVorticity(model)
ErtelPotentialVorticity KernelFunctionOperation at (Face, Face, Face)
├── grid: 1×1×4 RectilinearGrid{Float64, Flat, Flat, Bounded} on CPU with 0×0×3 halo
├── kernel_function: ertel_potential_vorticity_fff (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "Field", "Int64", "Int64", "Float64")
└── computes: Ertel potential vorticity  ω⃗ₜₒₜ · ∇b

julia> interior(Field(EPV))
1×1×5 view(::Array{Float64, 3}, 1:1, 1:1, 4:8) with eltype Float64:
[:, :, 1] =
 0.0

[:, :, 2] =
 1.0000000000000002e-10

[:, :, 3] =
 9.999999999999998e-11

[:, :, 4] =
 1.0000000000000002e-10

[:, :, 5] =
 1.0e-10
```

Note that EPV values are correctly calculated both in the interior and the boundaries. In the
interior and top boundary, EPV = f×N² = 10⁻¹⁰, while EPV = 0 at the bottom boundary since ∂b/∂z
is zero there.
"""
function ErtelPotentialVorticity(model; tracer_name = :b, thermal_wind = false, loc = (Face, Face, Face))
    validate_location(loc, "ErtelPotentialVorticity", (Face, Face, Face))
    return ErtelPotentialVorticity(model, model.velocities..., model.tracers[tracer_name], model.coriolis;
                                   thermal_wind, loc)
end

function ErtelPotentialVorticity(model, u, v, w, tracer, coriolis; thermal_wind = false, loc = (Face, Face, Face))
    validate_location(loc, "ErtelPotentialVorticity", (Face, Face, Face))
    fx, fy, fz = get_coriolis_frequency_components(coriolis)
    if thermal_wind
        return KernelFunctionOperation{Face, Face, Face}(potential_vorticity_in_thermal_wind_fff, model.grid,
                                                         u, v, tracer, fz)
    end
    return KernelFunctionOperation{Face, Face, Face}(ertel_potential_vorticity_fff, model.grid,
                                                     u, v, w, tracer, fx, fy, fz)
end

function ErtelPotentialVorticity(model, u, v, tracer, coriolis; thermal_wind = true, loc = (Face, Face, Face))
    thermal_wind || throw(ArgumentError("ErtelPotentialVorticity called without `w` requires `thermal_wind = true`"))
    validate_location(loc, "ErtelPotentialVorticity", (Face, Face, Face))
    _, _, fz = get_coriolis_frequency_components(coriolis)
    return KernelFunctionOperation{Face, Face, Face}(potential_vorticity_in_thermal_wind_fff, model.grid,
                                                     u, v, tracer, fz)
end

@inline function directional_ertel_potential_vorticity_fff(i, j, k, grid, u, v, w, b, params)

    dWdy =  ℑxᶠᵃᵃ(i, j, k, grid, ∂yᶜᶠᶠ, w) # C, C, F  → C, F, F → F, F, F
    dVdz =  ℑxᶠᵃᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v) # C, F, C  → C, F, F → F, F, F
    ω̂_x = dWdy - dVdz # F, F, F

    dUdz =  ℑyᵃᶠᵃ(i, j, k, grid, ∂zᶠᶜᶠ, u) # F, C, C  → F, C, F → F, F, F
    dWdx =  ℑyᵃᶠᵃ(i, j, k, grid, ∂xᶠᶜᶠ, w) # C, C, F  → F, C, F → F, F, F
    ω̂_y = dUdz - dWdx # F, F, F

    dVdx =  ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v) # C, F, C  → F, F, C → F, F, F
    dUdy =  ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u) # F, C, C  → F, F, C → F, F, F
    ω̂_z = dVdx - dUdy # F, F, F

    dbdx̂ = ℑyzᵃᶠᶠ(i, j, k, grid, ∂xᶠᶜᶜ, b) # C, C, C  → F, C, C → F, F, F
    dbdŷ = ℑxzᶠᵃᶠ(i, j, k, grid, ∂yᶜᶠᶜ, b) # C, C, C  → C, F, C → F, F, F
    dbdẑ = ℑxyᶠᶠᵃ(i, j, k, grid, ∂zᶜᶜᶠ, b) # C, C, C  → C, C, F → F, F, F

    ω_dir = ω̂_x * params.dir_x + ω̂_y * params.dir_y + ω̂_z * params.dir_z
    dbddir = dbdx̂ * params.dir_x + dbdŷ * params.dir_y + dbdẑ * params.dir_z

    return (params.f_dir + ω_dir) * dbddir
end

const DirectionalErtelPotentialVorticity = CustomKFO{<:typeof(directional_ertel_potential_vorticity_fff)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the contribution from a given `direction` to the Ertel Potential Vorticity
basde on a `model` and a `direction`. The Ertel Potential Vorticity is defined as

    EPV = ωₜₒₜ ⋅ ∇b

where ωₜₒₜ is the total (relative + planetary) vorticity vector, `b` is the buoyancy and ∇ is the gradient
operator.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; coriolis=FPlane(f=1e-4), buoyancy=BuoyancyTracer(), tracers=:b);

julia> DEPV = DirectionalErtelPotentialVorticity(model, (0, 0, 1))
DirectionalErtelPotentialVorticity KernelFunctionOperation at (Face, Face, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: directional_ertel_potential_vorticity_fff (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "Field", "NamedTuple")
└── computes: directional contribution to Ertel PV  (f̂ + ω̂)·∇b along a direction
```
"""
function DirectionalErtelPotentialVorticity(model, direction; tracer_name = :b, loc = (Face, Face, Face))
    validate_location(loc, "DirectionalErtelPotentialVorticity", (Face, Face, Face))
    return DirectionalErtelPotentialVorticity(model, direction, model.velocities..., model.tracers[tracer_name], model.coriolis; loc)
end


function DirectionalErtelPotentialVorticity(model, direction, u, v, w, tracer, coriolis; loc = (Face, Face, Face))
    validate_location(loc, "DirectionalErtelPotentialVorticity", (Face, Face, Face))

    fx, fy, fz = get_coriolis_frequency_components(coriolis)
    f_dir = sum([fx, fy, fz] .* direction)

    dir_x, dir_y, dir_z = direction
    return KernelFunctionOperation{Face, Face, Face}(directional_ertel_potential_vorticity_fff, model.grid,
                                                     u, v, w, tracer, (; f_dir, dir_x, dir_y, dir_z))
end
#---

#+++ Strain rate tensor
@inline fψ_plus_gφ²(i, j, k, grid, f, ψ, g, φ) = (f(i, j, k, grid, ψ) + g(i, j, k, grid, φ))^2

# SᵢⱼSᵢⱼ, the square of the modulus, which `KineticEnergyIsotropicDissipationRate` multiplies by 2ν
@inline function strain_rate_tensor_modulus_squared_ccc(i, j, k, grid, u, v, w)
    Sˣˣ² = ∂xᶜᶜᶜ(i, j, k, grid, u)^2
    Sʸʸ² = ∂yᶜᶜᶜ(i, j, k, grid, v)^2
    Sᶻᶻ² = ∂zᶜᶜᶜ(i, j, k, grid, w)^2

    Sˣʸ² = ℑxyᶜᶜᵃ(i, j, k, grid, fψ_plus_gφ², ∂yᶠᶠᶜ, u, ∂xᶠᶠᶜ, v) / 4
    Sˣᶻ² = ℑxzᶜᵃᶜ(i, j, k, grid, fψ_plus_gφ², ∂zᶠᶜᶠ, u, ∂xᶠᶜᶠ, w) / 4
    Sʸᶻ² = ℑyzᵃᶜᶜ(i, j, k, grid, fψ_plus_gφ², ∂zᶜᶠᶠ, v, ∂yᶜᶠᶠ, w) / 4

    return Sˣˣ² + Sʸʸ² + Sᶻᶻ² + 2 * (Sˣʸ² + Sˣᶻ² + Sʸᶻ²)
end

strain_rate_tensor_modulus_ccc(i, j, k, grid, u, v, w) = √(strain_rate_tensor_modulus_squared_ccc(i, j, k, grid, u, v, w))

const StrainRateTensorModulus = CustomKFO{<:typeof(strain_rate_tensor_modulus_ccc)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the modulus (absolute value) of the strain rate tensor `S`, which is defined as the
symmetric part of the velocity gradient tensor:

```
    Sᵢⱼ = ½(∂ⱼuᵢ + ∂ᵢuⱼ)
```
Its modulus is then defined (using Einstein summation notation) as

```
    || Sᵢⱼ || = √(Sᵢⱼ Sᵢⱼ)
```

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> S = StrainRateTensorModulus(model)
StrainRateTensorModulus KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: strain_rate_tensor_modulus_ccc (generic function with 1 method)
└── arguments: ("Field", "Field", "Field")
└── computes: strain-rate tensor modulus  √(SᵢⱼSᵢⱼ)
```
"""
function StrainRateTensorModulus(model; loc = (Center, Center, Center))
    validate_location(loc, "StrainRateTensorModulus", (Center, Center, Center))
    return KernelFunctionOperation{Center, Center, Center}(strain_rate_tensor_modulus_ccc, model.grid, model.velocities...)
end

# Strain-rate tensor components Sᵢⱼ = ½(∂ⱼuᵢ + ∂ᵢuⱼ) as a kernel-functor family parameterized by the
# component indices (i, j), each evaluated at its natural staggered location. Bundling them under one
# `StrainRateTensorKernel` type lets `const StrainRateTensor = CustomKFO{<:StrainRateTensorKernel}`
# below recognize every component, mirroring the `MixedLayerDepthKernel`/`BoxFilterKernel` pattern.
struct StrainRateTensorKernel{I, J} end

@inline (::StrainRateTensorKernel{1, 1})(i, j, k, grid, u)    = ∂xᶜᶜᶜ(i, j, k, grid, u)
@inline (::StrainRateTensorKernel{2, 2})(i, j, k, grid, v)    = ∂yᶜᶜᶜ(i, j, k, grid, v)
@inline (::StrainRateTensorKernel{3, 3})(i, j, k, grid, w)    = ∂zᶜᶜᶜ(i, j, k, grid, w)
@inline (::StrainRateTensorKernel{1, 2})(i, j, k, grid, u, v) = (∂yᶠᶠᶜ(i, j, k, grid, u) + ∂xᶠᶠᶜ(i, j, k, grid, v)) / 2
@inline (::StrainRateTensorKernel{1, 3})(i, j, k, grid, u, w) = (∂zᶠᶜᶠ(i, j, k, grid, u) + ∂xᶠᶜᶠ(i, j, k, grid, w)) / 2
@inline (::StrainRateTensorKernel{2, 3})(i, j, k, grid, v, w) = (∂zᶜᶠᶠ(i, j, k, grid, v) + ∂yᶜᶠᶠ(i, j, k, grid, w)) / 2

const StrainRateTensor = CustomKFO{<:StrainRateTensorKernel}

validate_dims(dims::Tuple{Vararg{Int}}) =
    (!isempty(dims) & all(d -> d in (1, 2, 3), dims) & allunique(dims)) ||
        throw(ArgumentError("`dims` must be a non-empty tuple of distinct integers drawn from (1, 2, 3); got $dims"))
validate_dims(dims) = throw(ArgumentError("`dims` must be a tuple of integers; got $(typeof(dims))"))

"""
    $(MethodSignatures(; defaults = true))

Return the components of the strain rate tensor `S`, defined as the symmetric part of the velocity
gradient tensor:

```
    Sᵢⱼ = ½(∂ⱼuᵢ + ∂ᵢuⱼ)
```

The result is a `NamedTuple` with the independent components, each a `KernelFunctionOperation`
living at its natural location on the staggered grid:

| Component | Definition         | Location |
|:---------:|:------------------:|:--------:|
| `S₁₁`     | `∂u/∂x`            | `ccc`    |
| `S₂₂`     | `∂v/∂y`            | `ccc`    |
| `S₃₃`     | `∂w/∂z`            | `ccc`    |
| `S₁₂`     | `½(∂u/∂y + ∂v/∂x)` | `ffc`    |
| `S₁₃`     | `½(∂u/∂z + ∂w/∂x)` | `fcf`    |
| `S₂₃`     | `½(∂v/∂z + ∂w/∂y)` | `cff`    |

The tensor is symmetric, so the remaining components follow from `Sⱼᵢ = Sᵢⱼ` (i.e. `S₂₁ = S₁₂`,
`S₃₁ = S₁₃`, `S₃₂ = S₂₃`).

`dims` selects which spatial directions (`1 → x`, `2 → y`, `3 → z`) enter the tensor: component
`Sᵢⱼ` is included only when both `i` and `j` are in `dims`. The default `dims = (1, 2, 3)` returns
the full tensor, while e.g. `dims = (1, 3)` returns the 2D strain rate tensor in the `x`–`z` plane
(`S₁₁`, `S₃₃`, `S₁₃`). Components are always ordered diagonals-first, independently of the order of
`dims`.

Each component can be wrapped in a `Field` and used with output writers, time-averaging, etc. Can
also be called as `StrainRateTensor(grid, u, v, w; dims)` to build the components from individual
velocity fields. See also [`StrainRateTensorModulus`](@ref) for the scalar modulus `√(SᵢⱼSᵢⱼ)`.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> S = StrainRateTensor(model);

julia> keys(S)
(:S₁₁, :S₂₂, :S₃₃, :S₁₂, :S₁₃, :S₂₃)

julia> S.S₁₃
StrainRateTensor KernelFunctionOperation at (Face, Center, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: Oceanostics.FlowDiagnostics.StrainRateTensorKernel{1, 3}
└── arguments: ("Field", "Field")
└── computes: strain-rate tensor component  ½(∂ⱼuᵢ + ∂ᵢuⱼ)
```
"""
StrainRateTensor(model; dims = (1, 2, 3)) = StrainRateTensor(model.grid, model.velocities...; dims)

function StrainRateTensor(grid::AbstractGrid, u, v, w; dims = (1, 2, 3))
    validate_dims(dims)
    want(ij...) = all(in(dims), ij) # keep component Sᵢⱼ only if every index it needs is in `dims`

    components = (
        S₁₁ = want(1)    ? KernelFunctionOperation{Center, Center, Center}(StrainRateTensorKernel{1, 1}(), grid, u) : nothing,
        S₂₂ = want(2)    ? KernelFunctionOperation{Center, Center, Center}(StrainRateTensorKernel{2, 2}(), grid, v) : nothing,
        S₃₃ = want(3)    ? KernelFunctionOperation{Center, Center, Center}(StrainRateTensorKernel{3, 3}(), grid, w) : nothing,
        S₁₂ = want(1, 2) ? KernelFunctionOperation{Face, Face, Center}(StrainRateTensorKernel{1, 2}(), grid, u, v) : nothing,
        S₁₃ = want(1, 3) ? KernelFunctionOperation{Face, Center, Face}(StrainRateTensorKernel{1, 3}(), grid, u, w) : nothing,
        S₂₃ = want(2, 3) ? KernelFunctionOperation{Center, Face, Face}(StrainRateTensorKernel{2, 3}(), grid, v, w) : nothing,
    )

    return (; (k => op for (k, op) in pairs(components) if op !== nothing)...)
end
#---

#+++ Vorticity tensor
@inline fψ_minus_gφ²(i, j, k, grid, f, ψ, g, φ) = (f(i, j, k, grid, ψ) - g(i, j, k, grid, φ))^2

function vorticity_tensor_modulus_ccc(i, j, k, grid, u, v, w)
    Ωˣʸ² = ℑxyᶜᶜᵃ(i, j, k, grid, fψ_minus_gφ², ∂yᶠᶠᶜ, u, ∂xᶠᶠᶜ, v) / 4
    Ωˣᶻ² = ℑxzᶜᵃᶜ(i, j, k, grid, fψ_minus_gφ², ∂zᶠᶜᶠ, u, ∂xᶠᶜᶠ, w) / 4
    Ωʸᶻ² = ℑyzᵃᶜᶜ(i, j, k, grid, fψ_minus_gφ², ∂zᶜᶠᶠ, v, ∂yᶜᶠᶠ, w) / 4

    Ωʸˣ² = ℑxyᶜᶜᵃ(i, j, k, grid, fψ_minus_gφ², ∂xᶠᶠᶜ, v, ∂yᶠᶠᶜ, u) / 4
    Ωᶻˣ² = ℑxzᶜᵃᶜ(i, j, k, grid, fψ_minus_gφ², ∂xᶠᶜᶠ, w, ∂zᶠᶜᶠ, u) / 4
    Ωᶻʸ² = ℑyzᵃᶜᶜ(i, j, k, grid, fψ_minus_gφ², ∂yᶜᶠᶠ, w, ∂zᶜᶠᶠ, v) / 4

    return √(Ωˣʸ² + Ωˣᶻ² + Ωʸᶻ² + Ωʸˣ² + Ωᶻˣ² + Ωᶻʸ²)
end

const VorticityTensorModulus = CustomKFO{<:typeof(vorticity_tensor_modulus_ccc)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the modulus (absolute value) of the vorticity tensor `Ω`, which is defined as the
antisymmetric part of the velocity gradient tensor:

```
    Ωᵢⱼ = ½(∂ⱼuᵢ - ∂ᵢuⱼ)
```
Its modulus is then defined (using Einstein summation notation) as

```
    || Ωᵢⱼ || = √(Ωᵢⱼ Ωᵢⱼ)
```

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> Ω = VorticityTensorModulus(model)
VorticityTensorModulus KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: vorticity_tensor_modulus_ccc (generic function with 1 method)
└── arguments: ("Field", "Field", "Field")
└── computes: vorticity tensor modulus  √(ΩᵢⱼΩᵢⱼ)
```
"""
function VorticityTensorModulus(model; loc = (Center, Center, Center))
    validate_location(loc, "VorticityTensorModulus", (Center, Center, Center))
    return KernelFunctionOperation{Center, Center, Center}(vorticity_tensor_modulus_ccc, model.grid, model.velocities...)
end

# Vorticity tensor components Ωᵢⱼ = ½(∂ⱼuᵢ - ∂ᵢuⱼ) as a kernel-functor family parameterized by the
# component indices (i, j), each evaluated at its natural staggered location. The diagonal components
# vanish identically (Ωᵢᵢ = 0), so they are not built. Bundling them under one `VorticityTensorKernel`
# type lets `const VorticityTensor = CustomKFO{<:VorticityTensorKernel}` below recognize every component.
struct VorticityTensorKernel{I, J} end

@inline (::VorticityTensorKernel{1, 2})(i, j, k, grid, u, v) = (∂yᶠᶠᶜ(i, j, k, grid, u) - ∂xᶠᶠᶜ(i, j, k, grid, v)) / 2
@inline (::VorticityTensorKernel{1, 3})(i, j, k, grid, u, w) = (∂zᶠᶜᶠ(i, j, k, grid, u) - ∂xᶠᶜᶠ(i, j, k, grid, w)) / 2
@inline (::VorticityTensorKernel{2, 3})(i, j, k, grid, v, w) = (∂zᶜᶠᶠ(i, j, k, grid, v) - ∂yᶜᶠᶠ(i, j, k, grid, w)) / 2

const VorticityTensor = CustomKFO{<:VorticityTensorKernel}

"""
    $(MethodSignatures(; defaults = true))

Return the components of the vorticity tensor `Ω`, defined as the antisymmetric part of the velocity
gradient tensor:

```
    Ωᵢⱼ = ½(∂ⱼuᵢ - ∂ᵢuⱼ)
```

The tensor is antisymmetric, so its diagonal vanishes (`Ω₁₁ = Ω₂₂ = Ω₃₃ = 0`) and only the
independent off-diagonal components are returned, as a `NamedTuple` of `KernelFunctionOperation`s,
each living at its natural location on the staggered grid:

| Component | Definition         | Location |
|:---------:|:------------------:|:--------:|
| `Ω₁₂`     | `½(∂u/∂y - ∂v/∂x)` | `ffc`    |
| `Ω₁₃`     | `½(∂u/∂z - ∂w/∂x)` | `fcf`    |
| `Ω₂₃`     | `½(∂v/∂z - ∂w/∂y)` | `cff`    |

The remaining off-diagonal components follow from antisymmetry, `Ωⱼᵢ = -Ωᵢⱼ` (i.e. `Ω₂₁ = -Ω₁₂`,
`Ω₃₁ = -Ω₁₃`, `Ω₃₂ = -Ω₂₃`).

`dims` selects which spatial directions (`1 → x`, `2 → y`, `3 → z`) enter the tensor: component
`Ωᵢⱼ` is included only when both `i` and `j` are in `dims`. The default `dims = (1, 2, 3)` returns
all three off-diagonal components, while e.g. `dims = (1, 3)` returns the single component in the
`x`–`z` plane (`Ω₁₃`). Because every component couples two distinct directions, a single-direction
`dims` (e.g. `dims = (1,)`) yields an empty tensor. Components are always ordered `Ω₁₂`, `Ω₁₃`,
`Ω₂₃`, independently of the order of `dims`.

Each component can be wrapped in a `Field` and used with output writers, time-averaging, etc. Can
also be called as `VorticityTensor(grid, u, v, w; dims)` to build the components from individual
velocity fields. See also [`VorticityTensorModulus`](@ref) for the scalar modulus `√(ΩᵢⱼΩᵢⱼ)`.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> Ω = VorticityTensor(model);

julia> keys(Ω)
(:Ω₁₂, :Ω₁₃, :Ω₂₃)

julia> Ω.Ω₁₃
VorticityTensor KernelFunctionOperation at (Face, Center, Face)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: Oceanostics.FlowDiagnostics.VorticityTensorKernel{1, 3}
└── arguments: ("Field", "Field")
└── computes: vorticity tensor component  ½(∂ⱼuᵢ - ∂ᵢuⱼ)
```
"""
VorticityTensor(model; dims = (1, 2, 3)) = VorticityTensor(model.grid, model.velocities...; dims)

function VorticityTensor(grid::AbstractGrid, u, v, w; dims = (1, 2, 3))
    validate_dims(dims)
    want(ij...) = all(in(dims), ij) # keep component Ωᵢⱼ only if every index it needs is in `dims`

    components = (
        Ω₁₂ = want(1, 2) ? KernelFunctionOperation{Face, Face, Center}(VorticityTensorKernel{1, 2}(), grid, u, v) : nothing,
        Ω₁₃ = want(1, 3) ? KernelFunctionOperation{Face, Center, Face}(VorticityTensorKernel{1, 3}(), grid, u, w) : nothing,
        Ω₂₃ = want(2, 3) ? KernelFunctionOperation{Center, Face, Face}(VorticityTensorKernel{2, 3}(), grid, v, w) : nothing,
    )

    return (; (k => op for (k, op) in pairs(components) if op !== nothing)...)
end

# From doi:10.1063/1.5124245
@inline function Q_velocity_gradient_tensor_invariant_ccc(i, j, k, grid, u, v, w)
    S² = strain_rate_tensor_modulus_ccc(i, j, k, grid, u, v, w)^2
    Ω² = vorticity_tensor_modulus_ccc(i, j, k, grid, u, v, w)^2
    return (Ω² - S²) / 2
end

const QVelocityGradientTensorInvariant = CustomKFO{<:typeof(Q_velocity_gradient_tensor_invariant_ccc)}
#---

#+++ Isotropic kinetic energy dissipation rate
@inline function isotropic_viscous_dissipation_rate_ccc(i, j, k, grid, u, v, w, p)
    ν = _νᶜᶜᶜ(i, j, k, grid, p.closure, p.closure_fields, p.clock, p.model_fields)
    return 2ν * strain_rate_tensor_modulus_squared_ccc(i, j, k, grid, u, v, w)
end

const KineticEnergyIsotropicDissipationRate = CustomKFO{<:typeof(isotropic_viscous_dissipation_rate_ccc)}

"""
    $(MethodSignatures(; defaults = true))

Calculate the isotropic kinetic energy dissipation rate

    ε = 2ν SᵢⱼSᵢⱼ,

where `Sᵢⱼ` is the strain rate tensor and `ν` is the viscosity, molecular or eddy, of an isotropic
turbulence closure, one whose `ν` is the same in every direction. Other closures throw an error.

`ε` does not in general close the kinetic energy budget, whose dissipation term is
[`KineticEnergyEquation.DissipationRate`](@ref Oceanostics.KineticEnergyEquation.DissipationRate).
For a viscous flux `τᵢⱼ = -2νSᵢⱼ` on a `NonhydrostaticModel` the two are the same quantity, but they
are discretized differently, so they differ on a stretched grid or where `ν` varies in space. On a
`HydrostaticFreeSurfaceModel`, which has no `w`-momentum equation, `ε` still includes the dissipation
of `½w²`, which the budget of `½(u² + v²)` does not carry.

`U`, `V` and `W` are means removed from the velocities before `Sᵢⱼ` is computed, which gives the
isotropic dissipation rate of the turbulent kinetic energy, `2νS′ᵢⱼS′ᵢⱼ`. The method that takes `u`,
`v`, `w`, `closure`, `closure_fields`, `model_fields` and `clock` in place of `model` builds it from
individual fields, with the same keywords. See also [`StrainRateTensorModulus`](@ref) for `√(SᵢⱼSᵢⱼ)`.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid; closure=ScalarDiffusivity(ν=1e-4));

julia> ε = KineticEnergyIsotropicDissipationRate(model)
KineticEnergyIsotropicDissipationRate KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: isotropic_viscous_dissipation_rate_ccc (generic function with 1 method)
└── arguments: ("Field", "Field", "Field", "NamedTuple")
└── computes: isotropic kinetic energy dissipation rate  2νSᵢⱼSᵢⱼ
```
"""
function KineticEnergyIsotropicDissipationRate(model; U=ZeroField(), V=ZeroField(), W=ZeroField(),
                                               location = (Center, Center, Center))
    u, v, w = model.velocities
    return KineticEnergyIsotropicDissipationRate(u, v, w, model.closure, model.closure_fields, fields(model), model.clock;
                                                 U, V, W, location)
end

function KineticEnergyIsotropicDissipationRate(u, v, w, closure, closure_fields, model_fields, clock;
                                               U=ZeroField(), V=ZeroField(), W=ZeroField(), location = (Center, Center, Center))
    validate_location(location, "KineticEnergyIsotropicDissipationRate")
    validate_dissipative_closure(closure)

    parameters = (; closure, closure_fields, clock, model_fields)
    return KernelFunctionOperation{Center, Center, Center}(isotropic_viscous_dissipation_rate_ccc, u.grid,
                                                           u - U, v - V, w - W, parameters)
end
#---

#+++ Stress tensor
# Stress tensor τᵢⱼ = uᵢuⱼ as a kernel-functor family parameterized by the component indices (i, j) and,
# for the diagonals, a `Collocated` flag (see `collocate_diagonals` in `StressTensor`): collocated
# `(ℑ uᵢ)²` at ccc, or interpolation-free `uᵢ²` at uᵢ's own location. Off-diagonals carry the flag too
# (always `false`) so the whole tensor shares one `StressTensorKernel` type, which lets
# `const StressTensor = CustomKFO{<:StressTensorKernel}` below recognize every component.
struct StressTensorKernel{I, J, Collocated} end

@inline (::StressTensorKernel{1, 1, true})(i, j, k, grid, u)     = ℑxᶜᵃᵃ(i, j, k, grid, u)^2
@inline (::StressTensorKernel{2, 2, true})(i, j, k, grid, v)     = ℑyᵃᶜᵃ(i, j, k, grid, v)^2
@inline (::StressTensorKernel{3, 3, true})(i, j, k, grid, w)     = ℑzᵃᵃᶜ(i, j, k, grid, w)^2
@inline (::StressTensorKernel{1, 1, false})(i, j, k, grid, u)    = @inbounds u[i, j, k]^2
@inline (::StressTensorKernel{2, 2, false})(i, j, k, grid, v)    = @inbounds v[i, j, k]^2
@inline (::StressTensorKernel{3, 3, false})(i, j, k, grid, w)    = @inbounds w[i, j, k]^2
@inline (::StressTensorKernel{1, 2, false})(i, j, k, grid, u, v) = ℑyᵃᶠᵃ(i, j, k, grid, u) * ℑxᶠᵃᵃ(i, j, k, grid, v)
@inline (::StressTensorKernel{1, 3, false})(i, j, k, grid, u, w) = ℑzᵃᵃᶠ(i, j, k, grid, u) * ℑxᶠᵃᵃ(i, j, k, grid, w)
@inline (::StressTensorKernel{2, 3, false})(i, j, k, grid, v, w) = ℑzᵃᵃᶠ(i, j, k, grid, v) * ℑyᵃᶠᵃ(i, j, k, grid, w)

const StressTensor = CustomKFO{<:StressTensorKernel}

"""
    $(MethodSignatures(; defaults = true))

Return the components of the (kinematic) stress tensor `τ`, defined as the outer product of the
velocity field with itself:

```
    τᵢⱼ = uᵢ uⱼ
```

The result is a `NamedTuple` of the independent components, each a `KernelFunctionOperation` living
at a location on the staggered grid.

The **off-diagonal** components are always evaluated at their natural edge location. Because each
couples two *different*, mutually-staggered velocities, the two factors must be interpolated to a
common point before multiplying — this is unavoidable, and the edge locations below are the
interpolation-minimal choice (one interpolation per factor):

| Component | Definition | Location |
|:---------:|:----------:|:--------:|
| `τ₁₂`     | `u v`      | `ffc`    |
| `τ₁₃`     | `u w`      | `fcf`    |
| `τ₂₃`     | `v w`      | `cff`    |

The **`collocate_diagonals`** keyword controls *only* where the diagonal components `τ₁₁, τ₂₂, τ₃₃`
live. It trades interpolation against collocation, and **defaults to `false`** (minimal
interpolation):

- `collocate_diagonals = false` (**default**): each diagonal is computed as `τᵢᵢ = uᵢ²` read
  *directly at `uᵢ`'s own location*, performing **no interpolation at all**. This is the cheapest
  and most accurate option. The trade-off is that the three diagonals end up at three *different*
  locations, so they are not collocated with each other or with the off-diagonals:

  | Component | Definition | Location |
  |:---------:|:----------:|:--------:|
  | `τ₁₁`     | `u u`      | `fcc`    |
  | `τ₂₂`     | `v v`      | `cfc`    |
  | `τ₃₃`     | `w w`      | `ccf`    |

- `collocate_diagonals = true`: each velocity is first interpolated to `ccc` and *then* squared,
  `τᵢᵢ = (ℑ uᵢ)²`, so all three diagonals share the single location `ccc`. Choose this when you need
  the diagonals collocated — e.g. to form the trace `τ₁₁ + τ₂₂ + τ₃₃` (twice the kinetic energy) or
  to treat `τ` as a single collocated tensor. The cost is one interpolation per diagonal:

  | Component | Definition | Location |
  |:---------:|:----------:|:--------:|
  | `τ₁₁`     | `u u`      | `ccc`    |
  | `τ₂₂`     | `v v`      | `ccc`    |
  | `τ₃₃`     | `w w`      | `ccc`    |

!!! warning "The two diagonal modes return different numbers"
    Interpolation and squaring do not commute, `(ℑ uᵢ)² ≠ ℑ(uᵢ²)`. The diagonals obtained with
    `collocate_diagonals = true` are therefore *not* the `false` values resampled at another point —
    they differ by an interpolation error. Pick the mode deliberately.

The tensor is symmetric, so the remaining components follow from `τⱼᵢ = τᵢⱼ` (i.e. `τ₂₁ = τ₁₂`,
`τ₃₁ = τ₁₃`, `τ₃₂ = τ₂₃`).

`dims` selects which spatial directions (`1 → x`, `2 → y`, `3 → z`) enter the tensor: component
`τᵢⱼ` is included only when both `i` and `j` are in `dims`. The default `dims = (1, 2, 3)` returns
the full tensor, while e.g. `dims = (1, 3)` returns the 2D stress tensor in the `x`–`z` plane
(`τ₁₁`, `τ₃₃`, `τ₁₃`). Components are always ordered diagonals-first, independently of the order of
`dims`.

Each component can be wrapped in a `Field` and used with output writers, time-averaging, etc. Can
also be called as `StressTensor(grid, u, v, w; dims, collocate_diagonals)` to build the components
from individual velocity fields. Building the tensor from perturbation velocities (e.g. via
`perturbation_fields`) yields the kinematic Reynolds stress tensor.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> τ = StressTensor(model);

julia> keys(τ)
(:τ₁₁, :τ₂₂, :τ₃₃, :τ₁₂, :τ₁₃, :τ₂₃)

julia> τ.τ₁₁
StressTensor KernelFunctionOperation at (Face, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: Oceanostics.FlowDiagnostics.StressTensorKernel{1, 1, false}
└── arguments: ("Field",)
└── computes: stress tensor component  uᵢuⱼ
```
"""
StressTensor(model; dims = (1, 2, 3), collocate_diagonals = false) =
    StressTensor(model.grid, model.velocities...; dims, collocate_diagonals)

function StressTensor(grid::AbstractGrid, u, v, w; dims = (1, 2, 3), collocate_diagonals = false)
    validate_dims(dims)
    want(ij...) = all(in(dims), ij) # keep component τᵢⱼ only if every index it needs is in `dims`

    if collocate_diagonals # τᵢᵢ = (ℑ uᵢ)² interpolated to a shared ccc location (one interpolation each)
        τ₁₁ = want(1) ? KernelFunctionOperation{Center, Center, Center}(StressTensorKernel{1, 1, true}(), grid, u) : nothing
        τ₂₂ = want(2) ? KernelFunctionOperation{Center, Center, Center}(StressTensorKernel{2, 2, true}(), grid, v) : nothing
        τ₃₃ = want(3) ? KernelFunctionOperation{Center, Center, Center}(StressTensorKernel{3, 3, true}(), grid, w) : nothing
    else # τᵢᵢ = uᵢ² read at each velocity's own location (no interpolation)
        τ₁₁ = want(1) ? KernelFunctionOperation{Face, Center, Center}(StressTensorKernel{1, 1, false}(), grid, u) : nothing
        τ₂₂ = want(2) ? KernelFunctionOperation{Center, Face, Center}(StressTensorKernel{2, 2, false}(), grid, v) : nothing
        τ₃₃ = want(3) ? KernelFunctionOperation{Center, Center, Face}(StressTensorKernel{3, 3, false}(), grid, w) : nothing
    end

    components = (;
        τ₁₁, τ₂₂, τ₃₃,
        τ₁₂ = want(1, 2) ? KernelFunctionOperation{Face, Face, Center}(StressTensorKernel{1, 2, false}(), grid, u, v) : nothing,
        τ₁₃ = want(1, 3) ? KernelFunctionOperation{Face, Center, Face}(StressTensorKernel{1, 3, false}(), grid, u, w) : nothing,
        τ₂₃ = want(2, 3) ? KernelFunctionOperation{Center, Face, Face}(StressTensorKernel{2, 3, false}(), grid, v, w) : nothing,
    )

    return (; (k => op for (k, op) in pairs(components) if op !== nothing)...)
end
#---

#+++ Collocation helper
# Collocate an operand at cell centers. The cross-scale fluxes (`KineticEnergyCrossScaleFlux`,
# `AvailablePotentialEnergyCrossScaleFlux`) interpolate every factor to `(Center, Center, Center)`
# before contracting, and both their modules already build on this one, so the helper lives here.
to_center(ψ) = @at (Center, Center, Center) ψ
#---

#+++ Subfilter covariance (generalized second moment)
"""
    $(MethodSignatures(; defaults = true))

Return a lazy `AbstractOperation` for the generalized subfilter covariance (second moment) of two
fields `a` and `b` under a low-pass spatial `filter` (overbar):

```
    τ(a, b) = filter(a·b) - filter(a)·filter(b)
```

co-located at `loc`. Here `filter(ψ)` is a normalized local average (e.g. an Oceanostics
`GaussianFilter` or `BoxFilter`) that splits a field into a filtered part `ψ̄` and a subfilter
fluctuation `ψ′ = ψ - ψ̄`. `τ(a, b)` is the part of the product `ab` that the filtered fields `ā b̄`
cannot represent on their own — the transport/stress carried by scales smaller than the filter width
(Aluie et al., 2018, *J. Phys. Oceanogr.*, doi:10.1175/JPO-D-17-0100.1).

Two common special cases are:

  - **Subfilter tracer flux** — `a = uᵢ` (a velocity component), `b = c` (a tracer):
    `τ(uᵢ, c) = filter(uᵢ c) - ūᵢ c̄`, the flux of `c` carried by subfilter scales.
  - **Subfilter momentum stress** — `a = uᵢ`, `b = uⱼ`: `τ(uᵢ, uⱼ) = filter(uᵢ uⱼ) - ūᵢ ūⱼ`, the
    subfilter (subgrid-scale) Reynolds-type stress component.

`a` and `b` (`Field`s or `AbstractOperation`s) are interpolated to the common location `loc` before
being multiplied and filtered, so they may originally live at different staggered-grid locations
(e.g. a `Face`-located velocity and a `Center`-located tracer). `filter` is any callable mapping a
field to its filtered counterpart, `ψ -> ψ̄`. The simplest choice is an Oceanostics filter
object, e.g. `filter = GaussianFilter(; dims=(1, 2), σ=0.1)`, which is applied to each field
internally.

The filtered pieces are materialized as `Field`s (so the separable filter's fast staged path fires);
the returned object is a lazy `AbstractOperation` over those computed fields, ready for `Field`,
`Integral`, and `OutputWriter`s.

When several covariances share a factor — e.g. the subfilter buoyancy flux `τ(b, uᵢ)`, whose `b̄` is
the same for every component — pass the pre-filtered factor as `filtered_a` (a `filter(a)` already
co-located at `loc`, typically a materialized `Field`) and it is used in place of filtering `a` here,
so the shared factor is filtered once rather than once per covariance.
"""
function subfilter_covariance(a, b, filter; loc = (Center, Center, Center), filtered_a = nothing)
    # co-locate operands at `loc`
    a_loc = @at loc a
    b_loc = @at loc b

    # Wrap some computations in Field to make them compile more easily on GPUs
    ā = isnothing(filtered_a) ? Field(filter(a_loc)) : filtered_a   # ⟨a⟩, possibly shared by the caller
    filtered_product = Field(filter(Field(a_loc * b_loc))) # ⟨a b⟩
    return filtered_product - ā * Field(filter(b_loc))  # ⟨a b⟩ - ⟨a⟩ ⟨b⟩
end
#---

#+++ Mixed layer depth
"""
    $(MethodSignatures(; defaults = true))

Calculate the value of the `Q` velocity gradient tensor invariant. This is usually just called `Q`
and it is generally used for identifying and visualizing vortices in fluid flow.

The definition and nomenclature comes from the equation for the eigenvalues `λ` of the velocity
gradient tensor `∂ⱼuᵢ`:

```
    λ³ + P λ² + Q λ + T = 0
```
from where `Q` is defined as

```
    Q = ½ (ΩᵢⱼΩᵢⱼ - SᵢⱼSᵢⱼ)
```
and where `Sᵢⱼ= ½(∂ⱼuᵢ + ∂ᵢuⱼ)` and `Ωᵢⱼ= ½(∂ⱼuᵢ - ∂ᵢuⱼ)`. More info about it can be found in
doi:10.1063/1.5124245.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> model = NonhydrostaticModel(grid);

julia> Qcrit = QVelocityGradientTensorInvariant(model)
QVelocityGradientTensorInvariant KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: Q_velocity_gradient_tensor_invariant_ccc (generic function with 1 method)
└── arguments: ("Field", "Field", "Field")
└── computes: Q velocity-gradient invariant  ½(ΩᵢⱼΩᵢⱼ - SᵢⱼSᵢⱼ)
```
"""
function QVelocityGradientTensorInvariant(model; loc = (Center, Center, Center))
    validate_location(loc, "QVelocityGradientTensorInvariant", (Center, Center, Center))
    return KernelFunctionOperation{Center, Center, Center}(Q_velocity_gradient_tensor_invariant_ccc, model.grid, model.velocities...)
end

const Q = QVelocityGradientTensorInvariant

"""
    $(TYPEDEF)
"""
struct MixedLayerDepthKernel{C}
    criterion::C
end

"""
    $(MethodSignatures(; defaults = true))

Returns the mixed layer depth: in each column, the `z` of the base of the mixed layer as `criterion`
defines it, or `-Inf` where the criterion is never met. The criteria are

- [`BuoyancyAnomalyCriterion`](@ref), the default, with a `threshold` of `-1e-4 g`: the base is where
  the buoyancy reaches its surface value plus `threshold`;
- [`DensityAnomalyCriterion`](@ref): the base is where the density reaches the surface density plus
  `threshold`;
- [`PotentialEnergyCriterion`](@ref): the base is the depth down to which an energy `energy` would
  mix the column.

Every criterion needs the arguments `buoyancy_formulation`, the buoyancy model, and `C`, the named
tuple of the tracers it uses: `(; b)` for a `BuoyancyTracer`, and `(; T, S)`, `(; T)` or `(; S)`
for a `SeawaterBuoyancy` (the latter two if it specifies a constant salinity or temperature).

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> C = (; b = CenterField(grid));

julia> h = MixedLayerDepth(grid, BuoyancyTracer(), C);

julia> h isa KernelFunctionOperation
true
```
"""
function MixedLayerDepth(grid::AbstractGrid, args...; criterion = BuoyancyAnomalyCriterion(convert(eltype(grid), -1e-4 * Oceananigans.defaults.gravitational_acceleration)))
    validate_criterion_model(criterion, args...)
    MLD = MixedLayerDepthKernel(criterion)
    return KernelFunctionOperation{Center, Center, Nothing}(MLD, grid, args...)
end

@inline function (MLD::MixedLayerDepthKernel)(i, j, k, grid, args...)
    kₘₗ = -1

    for k in grid.Nz-1:-1:1
        below_mixed_layer = MLD.criterion(i, j, k, grid, args...)
        kₘₗ = ifelse(below_mixed_layer & (kₘₗ < 0), k, kₘₗ)
    end

    zₘₗ = interpolate_from_nearest_cell(MLD.criterion, i, j, kₘₗ, grid, args...)
    return ifelse(kₘₗ == -1, -Inf, zₘₗ)
end

"""
    $(TYPEDEF)

An abstract mixed layer depth criterion where the base of the mixed layer is the depth at which
`anomaly` reaches its surface value plus `threshold`. The sign of `threshold` is the direction in
which `anomaly` changes with depth: negative for buoyancy, positive for density.

`AbstractAnomalyCriterion` types should provide a method for the function `anomaly` in the form
`anomaly(criterion, i, j, k, grid, args...)`, and should have a property `threshold`.
"""
abstract type AbstractAnomalyCriterion end

@inline function (criterion::AbstractAnomalyCriterion)(i, j, k, grid, args...)
    δ = criterion.threshold

    ref = (anomaly(criterion, i, j, grid.Nz, grid, args...) + anomaly(criterion, i, j, grid.Nz+1, grid, args...)) * convert(eltype(grid), 0.5)
    val = anomaly(criterion, i, j, k, grid,args...)

    return ifelse(δ < 0, val < ref + δ, val > ref + δ)
end

@inline function interpolate_from_nearest_cell(criterion::AbstractAnomalyCriterion, i, j, k, grid, args...)
    δ = criterion.threshold

    ref = (anomaly(criterion, i, j, grid.Nz, grid, args...) + anomaly(criterion, i, j, grid.Nz + 1, grid, args...)) * convert(eltype(grid), 0.5)

    k_val  = anomaly(criterion, i, j, k, grid, args...)
    k⁺_val = anomaly(criterion, i, j, k + 1, grid, args...)

    zₖ = znode(i, j, k, grid, Center(), Center(), Center())
    z₊ = znode(i, j, k+1, grid, Center(), Center(), Center())

    return zₖ + (z₊ - zₖ) * (ref + δ - k_val) / (k⁺_val - k_val)
end

"""
    $(TYPEDEF)

Defines the mixed layer to be the depth at which the buoyancy is more than `threshold` greater than
the surface buoyancy (but the pertubaton is usually negative).

When this model is used, the arguments `buoyancy_formulation` and `C` should be supplied where `C`
should be the named tuple `(; b)`, with `b` the buoyancy tracer.

```jldoctest
julia> using Oceanostics

julia> BuoyancyAnomalyCriterion(threshold = -1e-4)
BuoyancyAnomalyCriterion{Float64}(-0.0001)
```
"""
@kwdef struct BuoyancyAnomalyCriterion{FT} <: AbstractAnomalyCriterion
    threshold :: FT = -1e-4 * Oceananigans.defaults.gravitational_acceleration
end

validate_criterion_model(::BuoyancyAnomalyCriterion, args...) =
    throw(ArgumentError("For BuoyancyAnomalyCriterion you must supply the arguments `buoyancy_formulation` and `C`, " *
                        "where `C` is the named tuple `(; b)`, with `b` the buoyancy tracer."))

validate_criterion_model(::BuoyancyAnomalyCriterion, buoyancy_formulation, C) = nothing

@inline anomaly(::BuoyancyAnomalyCriterion, i, j, k, grid, buoyancy_formulation, C) = buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, buoyancy_formulation, C)

"""
    $(TYPEDEF)

Defines the mixed layer to be the depth at which the density is more than `threshold`
greater than the surface density.

When this model is used, the arguments `buoyancy_formulation` and `C` should be supplied where
`buoyancy_formulation` should be the buoyancy model, and `C` should be a named tuple of `(; T, S)`,
`(; T)` or `(; S)` (the latter two if the buoyancy model specifies a constant salinity or
temperature).

```jldoctest
julia> using Oceanostics

julia> DensityAnomalyCriterion()
DensityAnomalyCriterion{Float64}(1020.0, 9.80665, 0.125)
```
"""
@kwdef struct DensityAnomalyCriterion{FT} <: AbstractAnomalyCriterion
             reference_density :: FT = 1020.0
    gravitational_acceleration :: FT = Oceananigans.defaults.gravitational_acceleration
                     threshold :: FT = 0.125
end

function DensityAnomalyCriterion(buoyancy_formulation::SeawaterBuoyancy{<:Any, <:BoussinesqEquationOfState}; threshold = 0.125)
    ρᵣ = buoyancy_formulation.equation_of_state.reference_density
    g  = buoyancy_formulation.gravitational_acceleration

    return DensityAnomalyCriterion(ρᵣ, g, threshold)
end

validate_criterion_model(::DensityAnomalyCriterion, args...) =
    throw(ArgumentError("For DensityAnomalyCriterion you must supply the arguments `buoyancy_formulation` and `C`, " *
                        "where `C` is a named tuple of `(; T, S)`, `(; T)` or `(; S)`."))

validate_criterion_model(::DensityAnomalyCriterion, buoyancy_formulation, C) = nothing
    
@inline function anomaly(criterion::DensityAnomalyCriterion, i, j, k, grid, buoyancy_formulation, C)
    b = buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, buoyancy_formulation, C)

    ρᵣ = criterion.reference_density
    g  = criterion.gravitational_acceleration
    return - ρᵣ * b / g
end

"""
    $(TYPEDEF)

Defines the mixed layer to be the layer that an energy `energy`, in J m⁻², would mix: its base is
the depth `h` below the top of the column, `zₜ`, at which the potential energy needed to mix the
water above it into a uniform layer reaches `energy`
([Reichl et al., 2022](https://doi.org/10.1029/2021JC018140), Eq. 17). That energy is the
potential-energy anomaly of the layer, `ϕ(h) = ρᵣ ∫ (b - b̄) (z - zₜ) dz` from `zₜ - h` to `zₜ`,
with `b̄` the mean buoyancy of the layer and `ρᵣ` the `reference_density`, which converts buoyancy
into density. Through `ϕ` the depth depends on the stratification of the whole layer above it,
which a threshold does not see: under a uniform stratification `N²` from the surface the base is
`(12 energy / (ρᵣ N²))^(1/3)` deep, and that of a [`BuoyancyAnomalyCriterion`](@ref)
`-threshold / N²` deep.

With a `SeawaterBuoyancy` whose equation of state is a `BoussinesqEquationOfState`, the criterion
evaluates the density of every cell at `z = 0`: as in Reichl et al., it mixes potential density
referenced to the surface. The model's buoyancy, which evaluates the equation of state at the depth
of each cell, would give a uniform column a `ϕ` of its own. A `BuoyancyTracer` and a linear equation
of state are not affected.

Each cell is taken as uniform, as in MOM6's `diagnoseMLDbyEnergy`, so `ϕ` grows linearly with `h`
through each cell and the depth follows exactly, without iteration; it always lies below the top
cell. Water lighter than the mean of the water above it lowers `ϕ`, so an unstable column gets a
deeper base (Reichl et al. treat such columns no differently). A column that `energy` would mix down
to the bottom, or to an immersed bottom, gets `-Inf`.

Reichl et al. use 10 J m⁻², the default, and suggest 10 to 25 J m⁻² for depths consistent with those
of a 0.03 kg m⁻³ density threshold in summer; in winter that takes about 100 J m⁻² or more.

`PotentialEnergyCriterion(; energy = 10, reference_density = 1020)` sets both values, and
`PotentialEnergyCriterion(buoyancy_formulation; energy = 10)` takes `reference_density` from the
`BoussinesqEquationOfState` of a `SeawaterBuoyancy`, with which `ϕ` is exactly the potential-energy
anomaly of its potential density. When this criterion is used, the arguments `buoyancy_formulation`
and `C` should be supplied, as for the other criteria of [`MixedLayerDepth`](@ref).

```jldoctest
using Oceanostics

PotentialEnergyCriterion(energy = 25)

# output

PotentialEnergyCriterion{Float64}(25.0, 1020.0)
```
"""
struct PotentialEnergyCriterion{FT}
               energy :: FT
    reference_density :: FT
end

function PotentialEnergyCriterion(; energy = 10.0, reference_density = 1020.0)
    energy > 0 || throw(ArgumentError("PotentialEnergyCriterion needs a positive energy, not $energy."))
    reference_density > 0 ||
        throw(ArgumentError("PotentialEnergyCriterion needs a positive reference_density, not $reference_density."))

    return PotentialEnergyCriterion(promote(float(energy), float(reference_density))...)
end

PotentialEnergyCriterion(buoyancy_formulation::BoussinesqSeawaterBuoyancy; energy = 10.0) =
    PotentialEnergyCriterion(; energy, reference_density = buoyancy_formulation.equation_of_state.reference_density)

validate_criterion_model(::PotentialEnergyCriterion, args...) =
    throw(ArgumentError("For PotentialEnergyCriterion you must supply the arguments `buoyancy_formulation` and `C`, " *
                        "where `C` is the named tuple of the tracers that `buoyancy_formulation` uses."))

validate_criterion_model(::PotentialEnergyCriterion, buoyancy_formulation, C) = nothing

# The buoyancy of a cell with its density evaluated at `z = 0`, which `PotentialEnergyCriterion`
# mixes: `buoyancy_perturbationᶜᶜᶜ` evaluates a `BoussinesqEquationOfState` at the depth of the cell
@inline surface_referenced_buoyancy(i, j, k, grid, buoyancy_formulation, C) =
    buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, buoyancy_formulation, C)

@inline function surface_referenced_buoyancy(i, j, k, grid, buoyancy_formulation::BoussinesqSeawaterBuoyancy, C)
    T, S  = get_temperature_and_salinity(buoyancy_formulation, C)
    Θ, Sᴬ = θ_and_sᴬ(i, j, k, T, S)
    eos   = buoyancy_formulation.equation_of_state
    return - buoyancy_formulation.gravitational_acceleration * ρ′(Θ, Sᴬ, zero(eltype(grid)), eos) / eos.reference_density
end

@inline function (MLD::MixedLayerDepthKernel{<:PotentialEnergyCriterion})(i, j, k, grid, buoyancy_formulation, C)
    FT = eltype(grid)
    target = convert(FT, MLD.criterion.energy / MLD.criterion.reference_density) # ϕ / ρᵣ at the base, in m³ s⁻²
    b_top  = convert(FT, surface_referenced_buoyancy(i, j, grid.Nz, grid, buoyancy_formulation, C))

    # Going down the column: `D` is the thickness of the water above the cell, `B = ∫ (b - b_top) dz`
    # over that water and `Φ = ϕ / ρᵣ` of mixing it. Only water connected to the surface counts.
    D = B = Φ = h = zero(FT)
    reached   = false
    connected = true

    for k in grid.Nz:-1:1
        connected = connected & !inactive_cell(i, j, k, grid)
        bₖ = convert(FT, surface_referenced_buoyancy(i, j, k, grid, buoyancy_formulation, C))
        b  = ifelse(connected, bₖ - b_top, zero(FT))
        Δz = ifelse(connected, Δzᶜᶜᶜ(i, j, k, grid), zero(FT))

        # Mixing a further δ of the cell, whose buoyancy is uniform, adds (B - b D) δ / 2 to Φ
        dΦdh = (B - b * D) / 2
        crosses = !reached & (Φ + dΦdh * Δz >= target)
        h = ifelse(crosses, D + (target - Φ) / dΦdh, h)
        reached = reached | crosses

        Φ += dΦdh * Δz
        B += b * Δz
        D += Δz
    end

    zₜ = znode(i, j, grid.Nz + 1, grid, Center(), Center(), Face())
    return ifelse(reached, zₜ - h, convert(FT, -Inf))
end
#---

#+++ Bottom value
"""
    $(SIGNATURES)

Returns the value of the given `diagnostic` at the bottom, which can be either the bottom of the
domain (lowest vertical level) or an immersed bottom.

```jldoctest
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1));

julia> c = CenterField(grid);

julia> set!(c, (x, y, z) -> z);

julia> cᵇ = BottomCellValue(c);

julia> Field(cᵇ) isa Field
true
```
"""
function BottomCellValue(diagnostic)
    loc = location(diagnostic)
    instantiated_location = (L() for L in loc)
    condition_to_ban = KernelFunctionOperation{loc...}(bottommost_active_node, diagnostic.grid, instantiated_location...)
    return diagnostic * condition_to_ban
end
#---

end # module
