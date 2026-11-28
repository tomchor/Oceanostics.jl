module Oceanostics
using DocStringExtensions
using DocStringExtensions: MethodSignatures
using Oceananigans.AbstractOperations: KernelFunctionOperation

const CustomKFO{F} = KernelFunctionOperation{<:Any, <:Any, <:Any, <:Any, <:Any, F}

#+++ Module export
export TracerEquation, KineticEnergyEquation, FilteredKineticEnergyEquation, SubFilterKineticEnergyEquation, TurbulentKineticEnergyEquation, TracerVarianceEquation, PotentialEnergyEquation,
       BackgroundPotentialEnergyEquation, AvailablePotentialEnergyEquation, FilteredAvailablePotentialEnergyEquation,
       SubFilterAvailablePotentialEnergyEquation, UMomentumEquation, VMomentumEquation, WMomentumEquation
#---

#+++ TracerEquation exports
export TracerAdvection, TracerDiffusion, TracerImmersedDiffusion, TracerTotalDiffusion, TracerForcing,
       TracerXDiffusiveFlux, TracerYDiffusiveFlux,TracerZDiffusiveFlux
#---

#+++ UMomentumEquation exports
export UAdvection, UBuoyancyAcceleration, UCoriolisAcceleration, UPressureGradient, UBarotropicPressureGradient,
       UViscousDissipation, UImmersedViscousDissipation, UTotalViscousDissipation,
       UStokesShear, UStokesTendency, UForcing, UTendency
#---

#+++ VMomentumEquation exports
export VAdvection, VBuoyancyAcceleration, VCoriolisAcceleration, VPressureGradient, VBarotropicPressureGradient,
       VViscousDissipation, VImmersedViscousDissipation, VTotalViscousDissipation,
       VStokesShear, VStokesTendency, VForcing, VTendency
#---

#+++ WMomentumEquation exports
export WAdvection, WBuoyancyAcceleration, WCoriolisAcceleration,
       WViscousDissipation, WImmersedViscousDissipation, WTotalViscousDissipation,
       WStokesShear, WStokesTendency, WForcing, WTendency
#---

#+++ TracerVarianceEquation exports
export TracerVarianceTendency, TracerVarianceDissipationRate, TracerVarianceDiffusion
#---

#+++ KineticEnergyEquation exports
export KineticEnergy, KineticEnergyForcing, KineticEnergyPressureRedistribution, PotentialToKineticEnergyConversion,
       KineticEnergyDissipationRate, KineticEnergyIsotropicDissipationRate
#---

#+++ FilteredKineticEnergyEquation exports
export subfilter_stress_tensor, KineticEnergyCrossScaleFlux, FilteredKineticEnergyDissipationRate, FilteredKineticEnergy
#---

#+++ SubFilterKineticEnergyEquation exports
export SubFilterKineticEnergy, SubFilterKineticEnergyDissipationRate
#---

#+++ TurbulentKineticEnergyEquation exports
export TurbulentKineticEnergy,
       TurbulentKineticEnergyIsotropicDissipationRate,
       TurbulentKineticEnergyXShearProductionRate,
       TurbulentKineticEnergyYShearProductionRate,
       TurbulentKineticEnergyZShearProductionRate,
       TurbulentKineticEnergyShearProductionRate
#---

#+++ FlowDiagnostics exports
export GradientRichardsonNumber, RossbyNumber
export ErtelPotentialVorticity, ThermalWindPotentialVorticity
export DirectionalErtelPotentialVorticity
export StrainRateTensor, StrainRateTensorModulus
export VorticityTensor, VorticityTensorModulus
export Q, QVelocityGradientTensorInvariant
export StressTensor
export subfilter_covariance
export MixedLayerDepth, BuoyancyAnomalyCriterion, DensityAnomalyCriterion
export BottomCellValue
#---

#+++ SpatialFilters exports
export BoxFilter, GaussianFilter, check_filter_staging
#---

#+++ PotentialEnergyEquation exports
export PotentialEnergy, PotentialEnergyDiffusiveVerticalBuoyancyFlux
export PotentialEnergyTendency, PotentialEnergyAdvection, PotentialEnergyBuoyancyAdvection,
       PotentialEnergyDiffusion, PotentialEnergyBuoyancyDiffusion, PotentialEnergyForcing
#---

#+++ BackgroundPotentialEnergyEquation exports
# `reference_height`, `reference_buoyancy` and the reference-height methods are defined here and
# re-exported by `AvailablePotentialEnergyEquation`, since both budgets are built on them.
export BackgroundPotentialEnergy, reference_height, reference_buoyancy, reference_buoyancy_at_height
export ThreeDimensionalSort, HeavisideIntegral, VerticalSort, ProfileLookup
#---

#+++ AvailablePotentialEnergyEquation exports
export AvailablePotentialEnergy, AvailablePotentialEnergyDisplacementPotential, AvailablePotentialEnergyDissipationRate
export ReferenceBuoyancyAnomaly, AvailablePotentialToKineticEnergyConversion, AvailablePotentialEnergyReferenceTendency
#---

#+++ FilteredAvailablePotentialEnergyEquation exports
export FilteredAvailablePotentialEnergy, FilteredAvailablePotentialEnergyDisplacementPotential
export FilteredAvailablePotentialEnergyDissipationRate
export AvailablePotentialEnergyCrossScaleFlux, FilteredAvailablePotentialToKineticEnergyConversion
export FilteredAvailablePotentialEnergyReferenceTendency
#---

#+++ SubFilterAvailablePotentialEnergyEquation exports
export SubFilterAvailablePotentialEnergy, SubFilterAvailablePotentialEnergyDissipationRate
export SubFilterAvailablePotentialToKineticEnergyConversion, SubFilterAvailablePotentialEnergyReferenceTendency
#---

#+++ ProgressMessengers
export ProgressMessengers
#---

#+++ Utils for validation
# Right now, all kernels must be located at ccc
using Oceananigans.TurbulenceClosures: AbstractScalarDiffusivity, ThreeDimensionalFormulation
using Oceananigans.Grids: Center, Face

validate_location(location, type, valid_location=(Center, Center, Center)) =
    location != valid_location &&
        throw(ArgumentError("$type only supports location = $valid_location for now."))

validate_dissipative_closure(closure) = error("Cannot calculate dissipation rate for $closure")
validate_dissipative_closure(::AbstractScalarDiffusivity{<:Any, ThreeDimensionalFormulation}) = nothing
validate_dissipative_closure(closure_tuple::Tuple) = Tuple(validate_dissipative_closure(c) for c in closure_tuple)

# A diagnostic that reads a flux off the closure (`viscous_flux_*`, `diffusive_flux_*`) works with
# any closure that defines it, so `validate_dissipative_closure`, which admits only a
# three-dimensional `AbstractScalarDiffusivity`, would reject Smagorinsky, AMD and the rest for no
# reason. What breaks is having no closure at all, which is a legal model and which otherwise
# surfaces as a `MethodError` from inside the kernel, naming none of the caller's code.
validate_closure_supplies_a_flux(diagnostic, model) =
    isnothing(model.closure) &&
        throw(ArgumentError("`$diagnostic` reads its flux off the model's closure, but this model has no closure, \
                             so there is no flux to read. Build the model with one, e.g. \
                             `closure = ScalarDiffusivity(ν=..., κ=...)`."))
#---

#+++ Utils for advection schemes
using Oceananigans: AbstractModel
"""
    $(SIGNATURES)

Return the scheme `model` advects momentum with. `HydrostaticFreeSurfaceModel` and, since Oceananigans
0.112, `NonhydrostaticModel` keep their schemes in a `NamedTuple` with a `momentum` entry plus one
entry per tracer; an older `NonhydrostaticModel` carries a single scheme for everything, which is
returned as is.
"""
momentum_advection(model::AbstractModel) = momentum_advection(model.advection)
momentum_advection(advection::NamedTuple) = advection.momentum
momentum_advection(advection) = advection

"""
    $(SIGNATURES)

Return the scheme `model` advects the tracer `tracer_name` with. See `momentum_advection` for the two
layouts of `model.advection` this covers.
"""
tracer_advection(model::AbstractModel, tracer_name) = tracer_advection(model.advection, tracer_name)
tracer_advection(advection::NamedTuple, tracer_name) = advection[tracer_name]
tracer_advection(advection, tracer_name) = advection
#---

#+++ Utils for the velocities of the kinetic energy budgets
using Oceananigans: HydrostaticFreeSurfaceModel
using Oceananigans.Fields: ZeroField

"""
    $(SIGNATURES)

Return `velocities` as `(; u, v, w)`, with `w` replaced by a `ZeroField` when `model` has no
`w`-momentum equation. A `HydrostaticFreeSurfaceModel` steps `u` and `v` and diagnoses `w` from
continuity, so its kinetic energy is `½(u² + v²)` and the budgets of that energy, the filtered,
subfilter and turbulent ones included, have no `w` row. The terms of those budgets take the rows
they contract from here, so the rule is written once (#330). The isotropic dissipation rates are the
exception: they keep the `w` row on both model types. The diagnosed `w` still transports momentum,
and the diagnostics keep it wherever it does: in the momentum fluxes and in the `j = 3` column of a
contraction over `∂ⱼuᵢ`.
"""
prognostic_velocities(model, velocities = model.velocities) = (u = velocities.u, v = velocities.v, w = velocities.w)
prognostic_velocities(model::HydrostaticFreeSurfaceModel, velocities = model.velocities) =
    (u = velocities.u, v = velocities.v, w = ZeroField())

# The same choice as a type, for a kernel that takes the velocities themselves from `fields(model)`:
# `Val(true)` keeps the `w` row and `Val(false)` drops it
prognostic_w_row(model) = Val(true)
prognostic_w_row(::HydrostaticFreeSurfaceModel) = Val(false)
#---

#+++ Utils for free surfaces
"""
    $(SIGNATURES)

Return the free surface of `model`, or `nothing` when it has none. A `HydrostaticFreeSurfaceModel`
always has the slot; a `NonhydrostaticModel` has had it since Oceananigans 0.102 but fills it only when
built with a `free_surface`, and keeps a rigid lid otherwise. The free-surface diagnostics take this and
dispatch on `nothing`.
"""
model_free_surface(model) = hasproperty(model, :free_surface) ? model.free_surface : nothing

"""
    $(SIGNATURES)

Return the displacement `η` of `free_surface`, a `ZFaceField` windowed to the top face of the grid, or
`nothing` for a rigid lid. Oceananigans named the field `η` through 0.103 and `displacement` from 0.104
on, both inside the compat range.
"""
free_surface_displacement(free_surface) = hasproperty(free_surface, :displacement) ? free_surface.displacement : free_surface.η
free_surface_displacement(::Nothing) = nothing

using Oceananigans.Architectures: Adapt

"""
    SurfaceDisplacement(η)

Wrap the displacement `η` for use as a `KernelFunctionOperation` argument. `η` is a `Field` windowed to
the top face, `indices = (:, :, Nz+1)`, and handed to an operation as it is it would narrow the
operation's own indices to that face, which has no intersection with a three-dimensional result
(`intersect_indices`). The wrapper keeps the window out of that calculation and indexes like the field,
so the kernels read it on the top face explicitly. `nothing`, a rigid lid, passes through.
"""
struct SurfaceDisplacement{F}
    field :: F
end

SurfaceDisplacement(::Nothing) = nothing

Adapt.adapt_structure(to, η::SurfaceDisplacement) = SurfaceDisplacement(Adapt.adapt(to, η.field))

@inline Base.getindex(η::SurfaceDisplacement, i, j, k) = @inbounds η.field[i, j, k]

"""
    $(SIGNATURES)

Return the gravitational acceleration `g` of `free_surface`, which sets its pressure `gη`, or `nothing`
for a rigid lid.
"""
free_surface_gravitational_acceleration(free_surface) = free_surface.gravitational_acceleration
free_surface_gravitational_acceleration(::Nothing) = nothing
#---

#+++ Utils for background fields
using Oceananigans.Fields: Field, ZeroField
"""
    $(SIGNATURES)

Add background fields (velocities and tracers only) to their perturbations.
"""
function add_background_fields(model)

    velocities = model.velocities
    # Adds background velocities to their perturbations only if background velocity isn't ZeroField
    full_velocities = NamedTuple{keys(velocities)}((model.background_fields.velocities[key] isa ZeroField) ?
                                                    val :
                                                    Field(val + model.background_fields.velocities[key])
                                                    for (key, val) in zip(keys(velocities), velocities))
    tracers = model.tracers
    # Adds background tracer fields to their perturbations only if background tracer field isn't ZeroField
    full_tracers = NamedTuple{keys(tracers)}((model.background_fields.tracers[key] isa ZeroField) ?
                                              val :
                                              Field(val + model.background_fields.tracers[key])
                                              for (key, val) in zip(keys(tracers), tracers))

    return merge(full_velocities, full_tracers)
end
#---

#+++ Utils for removing mean fields
using Oceananigans: fields, location
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, DefaultBoundaryCondition
"""
    $(MethodSignatures(; defaults = true))

Remove mean fields, passed as keyword arguments such as `u = U`, from the velocities and tracers of
`model` with the same names, and return them with the rest of `fields(model)`, which includes the
auxiliary fields and, for a `HydrostaticFreeSurfaceModel`, the diagnostic `w`. A keyword that names no
velocity or tracer throws an `ArgumentError`. That includes `U` and `V`, which on a model with a
`SplitExplicitFreeSurface` name the barotropic transports rather than the means of `u` and `v`.

Each perturbation is a computed `Field` with boundary conditions of its own. They are zero flux at
every wall unless `perturbation_boundary_conditions` sets them, as a `NamedTuple` of
`FieldBoundaryConditions` keyed by field name, and a side left out keeps the default. At a wall where
the model field has a value or gradient condition, give the perturbation the condition it satisfies
there, or derivatives across the wall face come out zero. For a no-slip bottom and a horizontal mean of
`u`, that is
`perturbation_boundary_conditions = (u = FieldBoundaryConditions(bottom = ValueBoundaryCondition(0)),)`.
A computed `Field` fills its halos without the model's clock or fields, so the conditions have to be
constants.
"""
function perturbation_fields(model; perturbation_boundary_conditions = NamedTuple(), kwargs...)

    model_fields = fields(model)
    mean_fields = values(kwargs)
    bcs = perturbation_boundary_conditions

    accepted = filter(name -> name ∈ (:u, :v, :w) || name ∈ keys(model.tracers), keys(model_fields))
    for name in keys(mean_fields)
        name ∈ accepted ||
            throw(ArgumentError("`perturbation_fields` removes means from the velocities and tracers of the model, \
                                 $(join(accepted, ", ")), but got one for `$name`. Name each mean after its \
                                 field, e.g. `u = U`."))
    end
    for name in keys(bcs)
        haskey(mean_fields, name) && !(mean_fields[name] isa ZeroField) ||
            throw(ArgumentError("`perturbation_boundary_conditions` has an entry for `$name`, but no mean is removed \
                                 from `$name`, so there is no perturbation field to give them to."))
    end

    # Removes mean fields only if mean field is provided
    return NamedTuple{keys(model_fields)}(haskey(mean_fields, key) ?
                                          perturbation_field(val, mean_fields[key], get(bcs, key, nothing)) :
                                          val
                                          for (key,val) in zip(keys(model_fields), model_fields))
end

perturbation_field(field, mean, ::Nothing) = Field(field - mean)

# The sides the caller sets replace the zero-flux defaults of a computed `Field`; the others keep them
function perturbation_field(field, mean, bcs::FieldBoundaryConditions)
    perturbation = field - mean
    loc = Tuple(ℓ() for ℓ in location(perturbation))
    sides = (:west, :east, :south, :north, :bottom, :top, :immersed)
    given = (; (side => getproperty(bcs, side) for side in sides if !(getproperty(bcs, side) isa DefaultBoundaryCondition))...)
    return Field(perturbation; boundary_conditions = FieldBoundaryConditions(perturbation.grid, loc; given...))
end

perturbation_field(field, mean, bcs) =
    throw(ArgumentError("The boundary conditions of a perturbation are a `FieldBoundaryConditions`, got $(summary(bcs))."))
#---

#+++ Utils for Coriolis frequency
using Oceananigans: FPlane, ConstantCartesianCoriolis, AbstractModel
function get_coriolis_frequency_components(coriolis)
    if coriolis isa FPlane
        fx = fy = 0
        fz = coriolis.f
    elseif coriolis isa ConstantCartesianCoriolis
        fx = coriolis.fx
        fy = coriolis.fy
        fz = coriolis.fz
    elseif coriolis == nothing
        fx = fy = fz = 0
    else
        throw(ArgumentError("Extraction of rotation components is only implemented for `FPlane`, `ConstantCartesianCoriolis` and `nothing`."))
    end
    return fx, fy, fz
end

get_coriolis_frequency_components(model::AbstractModel) = get_coriolis_frequency_components(model.coriolis)
#---

#+++ A few utils for closure tuples:
using Oceananigans.TurbulenceClosures: νᶜᶜᶜ

# Fallbacks that capture "single closure" case
@inline _νᶜᶜᶜ(args...) = νᶜᶜᶜ(args...)

# End point
@inline _νᶜᶜᶜ(i, j, k, grid, closure_tuple::Tuple{}, K::Tuple{}, clock) = zero(grid)

# Unroll the loop over a tuple
@inline _νᶜᶜᶜ(i, j, k, grid, closure_tuple::Tuple, K::Tuple, clock) = νᶜᶜᶜ(i, j, k, grid, closure_tuple[1],     K[1],     clock) +
                                                                     _νᶜᶜᶜ(i, j, k, grid, closure_tuple[2:end], K[2:end], clock)
#---

# A module is included after every module it imports from (`using ..X`), which fixes the order below:
# `KineticEnergyEquation` precedes `PotentialEnergyEquation`, which starts the chain through the
# background and available potential energy modules; `FlowDiagnostics` and `SpatialFilters` precede
# the filtered and subfilter modules; and `SubFilterKineticEnergyEquation` comes after
# `SubFilterAvailablePotentialEnergyEquation`, whose APE-to-KE conversion it re-exports.
include("TracerEquation.jl")
include("UMomentumEquation.jl")
include("VMomentumEquation.jl")
include("WMomentumEquation.jl")
include("TracerVarianceEquation.jl")
include("KineticEnergyEquation.jl")
include("TurbulentKineticEnergyEquation.jl")
include("PotentialEnergyEquation.jl")
include("BackgroundPotentialEnergyEquation.jl")
include("AvailablePotentialEnergyEquation.jl")
include("FlowDiagnostics.jl")
include("SpatialFilters/SpatialFilters.jl")
include("FilteredKineticEnergyEquation.jl")
include("FilteredAvailablePotentialEnergyEquation.jl")
include("SubFilterAvailablePotentialEnergyEquation.jl")
include("SubFilterKineticEnergyEquation.jl")
include("ProgressMessengers/ProgressMessengers.jl")

using .TracerEquation, .UMomentumEquation, .VMomentumEquation, .WMomentumEquation, .TracerVarianceEquation, .KineticEnergyEquation, .TurbulentKineticEnergyEquation, .PotentialEnergyEquation
using .BackgroundPotentialEnergyEquation, .AvailablePotentialEnergyEquation
using .FlowDiagnostics
using .SpatialFilters
using .FilteredKineticEnergyEquation
using .FilteredAvailablePotentialEnergyEquation
using .SubFilterAvailablePotentialEnergyEquation
using .SubFilterKineticEnergyEquation
using .ProgressMessengers

#+++ Deprecated bindings
# `Φ` is the vertical component of the diffusive flux, not the flux vector, so the name gained
# `Vertical`. The old spelling resolves for one more release and warns when reached by name. It is
# declared here rather than in `PotentialEnergyEquation` because a binding deprecation is lost when the
# name is re-exported through another module, so the warning has to be attached where callers see it.
Base.@deprecate_binding PotentialEnergyDiffusiveBuoyancyFlux PotentialEnergyDiffusiveVerticalBuoyancyFlux
#---

#+++ Custom `show` for diagnostics
# Every diagnostic is a `KernelFunctionOperation` (KFO) under the hood, so by default it prints as the
# generic `KernelFunctionOperation at (…)`. Here we give each diagnostic alias its own header
# (`<Name> KernelFunctionOperation at (…)`, so it stays clear the object *is* still a KFO) plus a
# one-line description of what it computes. On color-capable streams the leading `<Name>` and the
# description are tinted with `DESCRIPTION_CRAYON`; everything else (grid, kernel_function, arguments)
# is delegated to Oceananigans' KFO `show`, so we don't duplicate (or drift from) its tree layout.
import Oceananigans.AbstractOperations: operation_name
using Crayons
export DESCRIPTION_CRAYON, set_description_color!

const DESCRIPTION_CRAYON = Ref(crayon"#00BFFF")

"""
    set_description_color!(c::Crayon)

Configure the [`Crayon`](https://github.com/KristofferC/Crayons.jl) used to color a diagnostic's
`show` output (the header's diagnostic name and the `└── computes: …` description line). Build a
`Crayon` with `Crayons.jl` (`using Crayons`), e.g. `crayon"red"` or `Crayon(foreground = :red)`.

```jldoctest
julia> using Oceanostics, Crayons

julia> set_description_color!(crayon"magenta");

julia> DESCRIPTION_CRAYON[] == crayon"magenta"
true
```
"""
set_description_color!(c::Crayon) = (DESCRIPTION_CRAYON[] = c)

"""
Print Oceananigans' KFO tree for `op`, then a `└── computes: …` line with the diagnostic's
`description`. On color-capable streams the leading `name` in the header and the description are tinted
with `DESCRIPTION_CRAYON`. The tree is rendered through Oceananigans' own KFO `show` (into a buffer) so
its layout is reused verbatim; we only recolor the diagnostic name, which is the header's prefix.
"""
function _show_diagnostic(io::IO, op, name, description)
    buf = IOBuffer()
    invoke(show, Tuple{IO, KernelFunctionOperation}, IOContext(buf, :color => false), op)
    body = String(take!(buf))
    colored = get(io, :color, false)
    if colored
        c = DESCRIPTION_CRAYON[]
        body = replace(body, name => string(c, name, inv(c)); count = 1) # header starts with `name`
    end
    print(io, body)
    isempty(description) && return nothing
    if colored
        c = DESCRIPTION_CRAYON[]
        print(io, "\n└── ", c, "computes: ", description, inv(c))
    else
        print(io, "\n└── computes: ", description)
    end
    return nothing
end

"""
Print the compact `summary(op)` one-liner (used when a diagnostic appears nested in a container, e.g.
the `NamedTuple` of components a tensor returns), tinting the leading `name` with `DESCRIPTION_CRAYON`
on color-capable streams — so the name matches the colored header of the multi-line `show`. The
summary starts with `name`, so we recolor only that prefix and leave the rest (` KernelFunctionOperation
at …`) untinted, exactly as the tree does.
"""
function _show_diagnostic_summary(io::IO, op, name)
    s = summary(op)
    if get(io, :color, false)
        c = DESCRIPTION_CRAYON[]
        s = replace(s, name => string(c, name, inv(c)); count = 1)
    end
    print(io, s)
    return nothing
end

"""
    @diagnostic_show T name [description]

Give the `CustomKFO` type alias `T` a custom display: rename its `show`/`summary` header to
`"<name> KernelFunctionOperation"`, and (when `description` is non-empty) append a
`└── computes: <description>` line to its multi-line `show`. On color-capable streams the leading
`<name>` and the description are tinted with `DESCRIPTION_CRAYON`. The header rename goes
through Oceananigans' `operation_name`, so it also propagates (uncolored) to `summary(op)` and to
`op`'s appearance inside larger operation trees and `Field` operand lines.

Following the Julia convention, the full multi-line tree is the *three-arg* `show` (used by the
REPL/`display` for a standalone object), while the *two-arg* `show` is the compact `summary(op)`
one-liner with the leading `<name>` tinted the same `DESCRIPTION_CRAYON` as the tree's header. This
keeps a diagnostic readable when it appears nested in a container — e.g. inside the `NamedTuple` of
components a tensor diagnostic returns, which would otherwise print one full tree per component.
"""
macro diagnostic_show(T, name, description="")
    T = esc(T)
    quote
        # `operation_name` is escaped so the method extends the function imported from Oceananigans
        # (hygiene would otherwise treat the unqualified name as a fresh, separate binding).
        $(esc(:operation_name))(::$T) = $name * " KernelFunctionOperation"
        Base.show(io::IO, ::MIME"text/plain", op::$T) = _show_diagnostic(io, op, $name, $description)
        Base.show(io::IO, op::$T) = _show_diagnostic_summary(io, op, $name)
    end
end

#+++ TracerEquation
@diagnostic_show TracerEquation.Advection         "TracerAdvection"          "tracer advection  ∂ⱼ(uⱼc)"
@diagnostic_show TracerEquation.Diffusion         "TracerDiffusion"          "tracer diffusion (interior)  ∂ⱼqᶜⱼ"
@diagnostic_show TracerEquation.ImmersedDiffusion "TracerImmersedDiffusion"  "tracer diffusion through immersed boundaries  ∂ⱼ𝓆ᶜⱼ"
@diagnostic_show TracerEquation.TotalDiffusion    "TracerTotalDiffusion"     "total tracer diffusion (interior + immersed)  ∂ⱼqᶜⱼ + ∂ⱼ𝓆ᶜⱼ"
@diagnostic_show TracerEquation.XDiffusiveFlux    "TracerXDiffusiveFlux"     "subgrid tracer diffusion in x determined by the configured closure"
@diagnostic_show TracerEquation.YDiffusiveFlux    "TracerYDiffusiveFlux"     "subgrid tracer diffusion in y determined by the configured closure"
@diagnostic_show TracerEquation.ZDiffusiveFlux    "TracerZDiffusiveFlux"     "subgrid tracer diffusion in z determined by the configured closure"
@diagnostic_show TracerEquation.Forcing           "TracerForcing"            "tracer forcing  Fᶜ"
#---

#+++ UMomentumEquation
@diagnostic_show UMomentumEquation.Advection                  "UAdvection"                  "advection of u-momentum  ∂ⱼ(uⱼu)"
@diagnostic_show UMomentumEquation.BuoyancyAcceleration       "UBuoyancyAcceleration"       "buoyancy acceleration (x)  ĝₓ b"
@diagnostic_show UMomentumEquation.CoriolisAcceleration       "UCoriolisAcceleration"       "Coriolis acceleration (x)  (f⃗ × u⃗)ₓ"
@diagnostic_show UMomentumEquation.PressureGradient           "UPressureGradient"           "hydrostatic pressure gradient (x)  ∂p/∂x"
@diagnostic_show UMomentumEquation.BarotropicPressureGradient "UBarotropicPressureGradient" "barotropic pressure gradient (x)  g ∂η/∂x"
@diagnostic_show UMomentumEquation.ViscousDissipation         "UViscousDissipation"         "viscous term (interior, x)  ∂ⱼτ₁ⱼ"
@diagnostic_show UMomentumEquation.ImmersedViscousDissipation "UImmersedViscousDissipation" "viscous term through immersed boundaries (x)  ∂ⱼτ₁ⱼ"
@diagnostic_show UMomentumEquation.TotalViscousDissipation    "UTotalViscousDissipation"    "total viscous term (interior + immersed, x)  ∂ⱼτ₁ⱼ"
@diagnostic_show UMomentumEquation.StokesShear                "UStokesShear"                "Stokes shear forcing (x)  ((∇ × u⃗ˢ) × u⃗)ₓ"
@diagnostic_show UMomentumEquation.StokesTendency             "UStokesTendency"             "Stokes drift tendency (x)  ∂uˢ/∂t"
@diagnostic_show UMomentumEquation.Forcing                    "UForcing"                    "momentum forcing (x)  Fᵘ"
@diagnostic_show UMomentumEquation.Tendency                   "UTendency"                   "total tendency of the u-momentum equation"
#---

#+++ VMomentumEquation
@diagnostic_show VMomentumEquation.Advection                  "VAdvection"                  "advection of v-momentum  ∂ⱼ(uⱼv)"
@diagnostic_show VMomentumEquation.BuoyancyAcceleration       "VBuoyancyAcceleration"       "buoyancy acceleration (y)  ĝ_y b"
@diagnostic_show VMomentumEquation.CoriolisAcceleration       "VCoriolisAcceleration"       "Coriolis acceleration (y)  (f⃗ × u⃗)_y"
@diagnostic_show VMomentumEquation.PressureGradient           "VPressureGradient"           "hydrostatic pressure gradient (y)  ∂p/∂y"
@diagnostic_show VMomentumEquation.BarotropicPressureGradient "VBarotropicPressureGradient" "barotropic pressure gradient (y)  g ∂η/∂y"
@diagnostic_show VMomentumEquation.ViscousDissipation         "VViscousDissipation"         "viscous term (interior, y)  ∂ⱼτ₂ⱼ"
@diagnostic_show VMomentumEquation.ImmersedViscousDissipation "VImmersedViscousDissipation" "viscous term through immersed boundaries (y)  ∂ⱼτ₂ⱼ"
@diagnostic_show VMomentumEquation.TotalViscousDissipation    "VTotalViscousDissipation"    "total viscous term (interior + immersed, y)  ∂ⱼτ₂ⱼ"
@diagnostic_show VMomentumEquation.StokesShear                "VStokesShear"                "Stokes shear forcing (y)  ((∇ × u⃗ˢ) × u⃗)_y"
@diagnostic_show VMomentumEquation.StokesTendency             "VStokesTendency"             "Stokes drift tendency (y)  ∂vˢ/∂t"
@diagnostic_show VMomentumEquation.Forcing                    "VForcing"                    "momentum forcing (y)  Fᵛ"
@diagnostic_show VMomentumEquation.Tendency                   "VTendency"                   "total tendency of the v-momentum equation"
#---

#+++ WMomentumEquation
@diagnostic_show WMomentumEquation.Advection                  "WAdvection"                  "advection of w-momentum  ∂ⱼ(uⱼw)"
@diagnostic_show WMomentumEquation.BuoyancyAcceleration       "WBuoyancyAcceleration"       "buoyancy acceleration (z)  ĝ_z b"
@diagnostic_show WMomentumEquation.CoriolisAcceleration       "WCoriolisAcceleration"       "Coriolis acceleration (z)  (f⃗ × u⃗)_z"
@diagnostic_show WMomentumEquation.ViscousDissipation         "WViscousDissipation"         "viscous term (interior, z)  ∂ⱼτ₃ⱼ"
@diagnostic_show WMomentumEquation.ImmersedViscousDissipation "WImmersedViscousDissipation" "viscous term through immersed boundaries (z)  ∂ⱼτ₃ⱼ"
@diagnostic_show WMomentumEquation.TotalViscousDissipation    "WTotalViscousDissipation"    "total viscous term (interior + immersed, z)  ∂ⱼτ₃ⱼ"
@diagnostic_show WMomentumEquation.StokesShear                "WStokesShear"                "Stokes shear forcing (z)  ((∇ × u⃗ˢ) × u⃗)_z"
@diagnostic_show WMomentumEquation.StokesTendency             "WStokesTendency"             "Stokes drift tendency (z)  ∂wˢ/∂t"
@diagnostic_show WMomentumEquation.Forcing                    "WForcing"                    "momentum forcing (z)  Fʷ"
@diagnostic_show WMomentumEquation.Tendency                   "WTendency"                   "total tendency of the w-momentum equation"
#---

#+++ TracerVarianceEquation
@diagnostic_show TracerVarianceEquation.TracerVarianceTendency        "TracerVarianceTendency"        "tracer variance tendency  2c ∂ₜc"
@diagnostic_show TracerVarianceEquation.TracerVarianceDiffusion       "TracerVarianceDiffusion"       "tracer variance diffusion  2c ∂ⱼqᶜⱼ"
@diagnostic_show TracerVarianceEquation.TracerVarianceDissipationRate "TracerVarianceDissipationRate" "tracer variance dissipation rate  -2 ∂ⱼc·qᶜⱼ"
#---

#+++ KineticEnergyEquation
@diagnostic_show KineticEnergyEquation.KineticEnergy                         "KineticEnergy"                         "kinetic energy  ½uᵢuᵢ"
@diagnostic_show KineticEnergyEquation.KineticEnergyTendency                 "KineticEnergyTendency"                 "kinetic energy tendency  uᵢGᵢ (excl. nonhydrostatic pressure)"
@diagnostic_show KineticEnergyEquation.KineticEnergyAdvection                "KineticEnergyAdvection"                "kinetic energy advection  uᵢ∂ⱼ(uᵢuⱼ)"
@diagnostic_show KineticEnergyEquation.KineticEnergyStress                   "KineticEnergyStress"                   "kinetic energy stress/diffusion  uᵢ∂ⱼτᵢⱼ"
@diagnostic_show KineticEnergyEquation.KineticEnergyForcing                  "KineticEnergyForcing"                  "kinetic energy forcing  uᵢFᵤᵢ"
@diagnostic_show KineticEnergyEquation.KineticEnergyPressureRedistribution   "KineticEnergyPressureRedistribution"   "kinetic energy pressure redistribution  uᵢ∂ᵢp"
@diagnostic_show KineticEnergyEquation.PotentialToKineticEnergyConversion    "PotentialToKineticEnergyConversion"    "potential to kinetic energy conversion  uᵢbᵢ"
@diagnostic_show KineticEnergyEquation.KineticEnergyDissipationRate          "KineticEnergyDissipationRate"          "kinetic energy dissipation rate  -∂ⱼuᵢ·τᵢⱼ"
@diagnostic_show KineticEnergyEquation.KineticEnergyIsotropicDissipationRate "KineticEnergyIsotropicDissipationRate" "isotropic kinetic energy dissipation rate  2νSᵢⱼSᵢⱼ"
#---

#+++ FilteredKineticEnergyEquation
# The single-`KernelFunctionOperation` diagnostics get a custom display; `subfilter_stress_tensor`
# returns a `NamedTuple` of components, like `StressTensor`/`StrainRateTensor`, so it has none.
@diagnostic_show FilteredKineticEnergyEquation.FilteredKineticEnergy                "FilteredKineticEnergy"                "kinetic energy of the filtered flow  ½ūᵢūᵢ"
@diagnostic_show FilteredKineticEnergyEquation.KineticEnergyCrossScaleFlux          "KineticEnergyCrossScaleFlux"          "cross-scale kinetic energy flux  -τᵢⱼ∂ⱼūᵢ"
@diagnostic_show FilteredKineticEnergyEquation.FilteredKineticEnergyDissipationRate "FilteredKineticEnergyDissipationRate" "filtered kinetic energy dissipation rate  -∂ⱼūᵢ·τ̄ᵢⱼ"
#---

#+++ SubFilterKineticEnergyEquation
@diagnostic_show SubFilterKineticEnergyEquation.SubFilterKineticEnergy                 "SubFilterKineticEnergy"                 "subfilter kinetic energy  ½τᵢᵢ"
@diagnostic_show SubFilterKineticEnergyEquation.SubFilterKineticEnergyDissipationRate  "SubFilterKineticEnergyDissipationRate"  "subfilter kinetic energy dissipation rate  filter(εₖ) - εₖˡ"
#---

#+++ TurbulentKineticEnergyEquation
@diagnostic_show TurbulentKineticEnergyEquation.TurbulentKineticEnergy                     "TurbulentKineticEnergy"                     "turbulent kinetic energy  ½uᵢ′uᵢ′"
@diagnostic_show TurbulentKineticEnergyEquation.TurbulentKineticEnergyXShearProductionRate "TurbulentKineticEnergyXShearProductionRate" "TKE shear production (x)  -uᵢ′u′ ∂ₓUᵢ"
@diagnostic_show TurbulentKineticEnergyEquation.TurbulentKineticEnergyYShearProductionRate "TurbulentKineticEnergyYShearProductionRate" "TKE shear production (y)  -uᵢ′v′ ∂_yUᵢ"
@diagnostic_show TurbulentKineticEnergyEquation.TurbulentKineticEnergyZShearProductionRate "TurbulentKineticEnergyZShearProductionRate" "TKE shear production (z)  -uᵢ′w′ ∂_zUᵢ"
@diagnostic_show TurbulentKineticEnergyEquation.TurbulentKineticEnergyShearProductionRate  "TurbulentKineticEnergyShearProductionRate"  "total TKE shear production  -uᵢ′uⱼ′ ∂ⱼUᵢ"
#---

#+++ PotentialEnergyEquation
@diagnostic_show PotentialEnergyEquation.PotentialEnergy               "PotentialEnergy"                     "potential energy per unit mass  -bz"
@diagnostic_show PotentialEnergyEquation.Tendency                      "PotentialEnergyTendency"             "potential energy tendency  -z ∂ₜb"
@diagnostic_show PotentialEnergyEquation.Advection                     "PotentialEnergyAdvection"            "potential energy advection  ∂ⱼ(uⱼeₚ)"
@diagnostic_show PotentialEnergyEquation.BuoyancyAdvection             "PotentialEnergyBuoyancyAdvection"    "potential energy buoyancy advection  z ∂ⱼ(uⱼb)"
@diagnostic_show PotentialEnergyEquation.Diffusion                     "PotentialEnergyDiffusion"            "potential energy diffusive transport  ∂ⱼ(z qⱼ)"
@diagnostic_show PotentialEnergyEquation.BuoyancyDiffusion             "PotentialEnergyBuoyancyDiffusion"    "potential energy buoyancy diffusion  z ∂ⱼqⱼ"
@diagnostic_show PotentialEnergyEquation.Forcing                       "PotentialEnergyForcing"              "potential energy forcing  -z Fᵇ"
@diagnostic_show PotentialEnergyEquation.DiffusiveVerticalBuoyancyFlux "PotentialEnergyDiffusiveVerticalBuoyancyFlux" "diffusive vertical buoyancy flux  κ ∂b/∂z = -q₃"
#---

#+++ BackgroundPotentialEnergyEquation
@diagnostic_show BackgroundPotentialEnergyEquation.BackgroundPotentialEnergy "BackgroundPotentialEnergy" "background potential energy per unit mass  -bz✶"
#---

#+++ AvailablePotentialEnergyEquation
@diagnostic_show AvailablePotentialEnergyEquation.AvailablePotentialEnergy                      "AvailablePotentialEnergy"                "local available potential energy density  ∫[b✶(z̃) - b]dz̃ ≥ 0"
@diagnostic_show AvailablePotentialEnergyEquation.AvailablePotentialEnergyDisplacementPotential "AvailablePotentialEnergyDisplacementPotential" "displacement potential  z✶ - z"
@diagnostic_show AvailablePotentialEnergyEquation.AvailablePotentialEnergyDissipationRate       "AvailablePotentialEnergyDissipationRate" "available potential energy dissipation rate  -qᵢ∂ᵢΥ"
@diagnostic_show AvailablePotentialEnergyEquation.ReferenceBuoyancyAnomaly                      "ReferenceBuoyancyAnomaly"                "reference buoyancy anomaly  b - b✶(z)"
@diagnostic_show AvailablePotentialEnergyEquation.AvailablePotentialToKineticEnergyConversion   "AvailablePotentialToKineticEnergyConversion" "available potential to kinetic energy conversion  wbᵣ"
@diagnostic_show AvailablePotentialEnergyEquation.AvailablePotentialEnergyReferenceTendency     "AvailablePotentialEnergyReferenceTendency" "available potential energy reference tendency  ∫∂ₜb✶(z̃)dz̃ from z✶ to z"
#---

#+++ FilteredAvailablePotentialEnergyEquation
@diagnostic_show FilteredAvailablePotentialEnergyEquation.FilteredAvailablePotentialEnergy                      "FilteredAvailablePotentialEnergy"                "available potential energy of the filtered buoyancy  eₐ(b̄, z)"
@diagnostic_show FilteredAvailablePotentialEnergyEquation.FilteredAvailablePotentialEnergyDisplacementPotential "FilteredAvailablePotentialEnergyDisplacementPotential" "displacement potential of the filtered buoyancy  z✶(b̄) - z"
@diagnostic_show FilteredAvailablePotentialEnergyEquation.FilteredAvailablePotentialEnergyDissipationRate       "FilteredAvailablePotentialEnergyDissipationRate" "available potential energy dissipation rate of the filtered buoyancy  -q̄ᵢ∂ᵢΥˡ"
@diagnostic_show FilteredAvailablePotentialEnergyEquation.AvailablePotentialEnergyCrossScaleFlux                "AvailablePotentialEnergyCrossScaleFlux"            "cross-scale available potential energy flux  -τ(uᵢ, b)∂ᵢΥˡ"
@diagnostic_show FilteredAvailablePotentialEnergyEquation.FilteredAvailablePotentialToKineticEnergyConversion   "FilteredAvailablePotentialToKineticEnergyConversion" "filtered APE to filtered KE conversion  w̄ b̄ᵣ"
@diagnostic_show FilteredAvailablePotentialEnergyEquation.FilteredAvailablePotentialEnergyReferenceTendency     "FilteredAvailablePotentialEnergyReferenceTendency" "available potential energy reference tendency of the filtered buoyancy  ∫∂ₜb✶(z̃)dz̃ from z✶(b̄) to z"
#---

#+++ SubFilterAvailablePotentialEnergyEquation
@diagnostic_show SubFilterAvailablePotentialEnergyEquation.SubFilterAvailablePotentialEnergy                    "SubFilterAvailablePotentialEnergy"                "subfilter available potential energy  filter(eₐ) - eₐˡ"
@diagnostic_show SubFilterAvailablePotentialEnergyEquation.SubFilterAvailablePotentialEnergyDissipationRate     "SubFilterAvailablePotentialEnergyDissipationRate" "subfilter available potential energy dissipation rate  filter(εₐ) - εₐˡ"
@diagnostic_show SubFilterAvailablePotentialEnergyEquation.SubFilterAvailablePotentialToKineticEnergyConversion "SubFilterAvailablePotentialToKineticEnergyConversion" "subfilter APE to KE conversion  filter(wbᵣ) - w̄ b̄ᵣ"
@diagnostic_show SubFilterAvailablePotentialEnergyEquation.SubFilterAvailablePotentialEnergyReferenceTendency   "SubFilterAvailablePotentialEnergyReferenceTendency" "subfilter available potential energy reference tendency  filter(R) - Rˡ"
#---

#+++ FlowDiagnostics
@diagnostic_show FlowDiagnostics.GradientRichardsonNumber           "GradientRichardsonNumber"           "Richardson number  (∂b/∂z) / |∂u⃗ₕ/∂z|²"
@diagnostic_show FlowDiagnostics.RossbyNumber                       "RossbyNumber"                       "Rossby number  ωᶻ/f"
@diagnostic_show FlowDiagnostics.ErtelPotentialVorticity            "ErtelPotentialVorticity"            "Ertel potential vorticity  ω⃗ₜₒₜ · ∇b"
@diagnostic_show FlowDiagnostics.ThermalWindPotentialVorticity      "ThermalWindPotentialVorticity"      "Ertel PV, thermal-wind form  (f + ωᶻ)∂b/∂z - f((∂U/∂z)² + (∂V/∂z)²)"
@diagnostic_show FlowDiagnostics.DirectionalErtelPotentialVorticity "DirectionalErtelPotentialVorticity" "directional contribution to Ertel PV  (f̂ + ω̂)·∇b along a direction"
@diagnostic_show FlowDiagnostics.StrainRateTensorModulus            "StrainRateTensorModulus"            "strain-rate tensor modulus  √(SᵢⱼSᵢⱼ)"
@diagnostic_show FlowDiagnostics.VorticityTensorModulus             "VorticityTensorModulus"             "vorticity tensor modulus  √(ΩᵢⱼΩᵢⱼ)"
@diagnostic_show FlowDiagnostics.QVelocityGradientTensorInvariant   "QVelocityGradientTensorInvariant"   "Q velocity-gradient invariant  ½(ΩᵢⱼΩᵢⱼ - SᵢⱼSᵢⱼ)"
@diagnostic_show FlowDiagnostics.StrainRateTensor                   "StrainRateTensor"                   "strain-rate tensor component  ½(∂ⱼuᵢ + ∂ᵢuⱼ)"
@diagnostic_show FlowDiagnostics.VorticityTensor                    "VorticityTensor"                    "vorticity tensor component  ½(∂ⱼuᵢ - ∂ᵢuⱼ)"
@diagnostic_show FlowDiagnostics.StressTensor                       "StressTensor"                       "stress tensor component  uᵢuⱼ"
@diagnostic_show CustomKFO{<:FlowDiagnostics.MixedLayerDepthKernel} "MixedLayerDepth"                    "mixed layer depth (shallowest depth where the criterion is met)"
#---

#+++ SpatialFilters
@diagnostic_show SpatialFilters.BoxFilter      "BoxFilter"      "local box-average (running mean) of the operand"
@diagnostic_show SpatialFilters.GaussianFilter "GaussianFilter" "local Gaussian-weighted average of the operand"
#---
#---

end # module
