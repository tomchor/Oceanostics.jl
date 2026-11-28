using Test
using CUDA: @allowscalar

using Oceananigans
using Oceananigans.Fields: location
using Oceananigans.TurbulenceClosures: AbstractScalarDiffusivity, ThreeDimensionalFormulation

using Oceanostics
using Oceanostics: perturbation_fields

# Include common test utilities
include("test_utils.jl")

#+++ Test options
# The velocity diagnostics need no buoyancy or tracer, so their models take only the Coriolis force of
# `model_kwargs`
velocity_model_kwargs = (coriolis = FPlane(f=1e-4),)
#---

#+++ Test functions
function test_velocity_only_flow_diagnostics(model)
    op = RossbyNumber(model;)
    @test op isa RossbyNumber
    Ro = Field(op)
    @test all(interior(Ro) .≈ 0)

    op = RossbyNumber(model, model.velocities..., model.coriolis)
    @test op isa RossbyNumber
    Ro = Field(op)
    @test all(interior(Ro) .≈ 0)

    op = RossbyNumber(model; dUdy_bg=1, dVdx_bg=1)
    @test op isa RossbyNumber
    Ro = Field(op)
    @test all(interior(Ro) .≈ 0)

    op = StrainRateTensorModulus(model)
    @test op isa StrainRateTensorModulus
    S = Field(op)
    @test all(interior(S) .≈ 0)

    Sij = StrainRateTensor(model)
    @test keys(Sij) == (:S₁₁, :S₂₂, :S₃₃, :S₁₂, :S₁₃, :S₂₃)
    @test all(Sᵢⱼ -> Sᵢⱼ isa StrainRateTensor, Sij) # every component is recognized by the type alias
    @test location(Sij.S₁₁) == (Center, Center, Center)
    @test location(Sij.S₁₂) == (Face, Face, Center)
    @test location(Sij.S₁₃) == (Face, Center, Face)
    @test location(Sij.S₂₃) == (Center, Face, Face)
    @allowscalar @test Sij == StrainRateTensor(model.grid, model.velocities...) # field-based constructor agrees
    for Sᵢⱼ in Sij
        @test all(interior(Field(Sᵢⱼ)) .≈ 0)
    end

    # `dims` selects sub-dimensional strain tensors: Sᵢⱼ is kept only if both i and j are in `dims`
    @test keys(StrainRateTensor(model; dims=(1, 2, 3))) == keys(Sij)
    @test keys(StrainRateTensor(model; dims=(1, 2))) == (:S₁₁, :S₂₂, :S₁₂)
    @test keys(StrainRateTensor(model; dims=(1, 3))) == (:S₁₁, :S₃₃, :S₁₃)
    @test keys(StrainRateTensor(model; dims=(2, 3))) == (:S₂₂, :S₃₃, :S₂₃)
    @test keys(StrainRateTensor(model; dims=(1,)))   == (:S₁₁,)
    @test keys(StrainRateTensor(model; dims=(2,)))   == (:S₂₂,)
    @test keys(StrainRateTensor(model; dims=(3,)))   == (:S₃₃,)
    @test keys(StrainRateTensor(model; dims=(3, 1))) == (:S₁₁, :S₃₃, :S₁₃) # order of `dims` doesn't matter

    # selected components are the very same KFOs as in the full tensor, and `dims` is forwarded
    Sxz = StrainRateTensor(model; dims=(1, 3))
    @allowscalar @test (Sxz.S₁₁, Sxz.S₃₃, Sxz.S₁₃) == (Sij.S₁₁, Sij.S₃₃, Sij.S₁₃)
    @allowscalar @test Sxz == StrainRateTensor(model.grid, model.velocities...; dims=(1, 3))

    # invalid `dims` are rejected
    @test_throws ArgumentError StrainRateTensor(model; dims=(1, 4))
    @test_throws ArgumentError StrainRateTensor(model; dims=(1, 1))
    @test_throws ArgumentError StrainRateTensor(model; dims=())
    @test_throws ArgumentError StrainRateTensor(model; dims=1)

    τij = StressTensor(model)
    @test keys(τij) == (:τ₁₁, :τ₂₂, :τ₃₃, :τ₁₂, :τ₁₃, :τ₂₃)
    @test all(τᵢⱼ -> τᵢⱼ isa StressTensor, τij) # every component is recognized by the type alias
    # default `collocate_diagonals = false`: diagonals are interpolation-free, at each velocity's location
    @test location(τij.τ₁₁) == (Face, Center, Center)
    @test location(τij.τ₂₂) == (Center, Face, Center)
    @test location(τij.τ₃₃) == (Center, Center, Face)
    @test location(τij.τ₁₂) == (Face, Face, Center)
    @test location(τij.τ₁₃) == (Face, Center, Face)
    @test location(τij.τ₂₃) == (Center, Face, Face)
    @allowscalar @test τij == StressTensor(model.grid, model.velocities...) # field-based constructor agrees
    @allowscalar @test τij == StressTensor(model; collocate_diagonals=false) # the default
    for τᵢⱼ in τij
        @test Field(τᵢⱼ) isa Field # every component is computable
    end

    # `collocate_diagonals = true`: diagonals are interpolated to a shared ccc location instead
    τij_c = StressTensor(model; collocate_diagonals=true)
    @test keys(τij_c) == keys(τij)
    @test all(τᵢⱼ -> τᵢⱼ isa StressTensor, τij_c) # collocated diagonals are recognized too
    @test location(τij_c.τ₁₁) == (Center, Center, Center)
    @test location(τij_c.τ₂₂) == (Center, Center, Center)
    @test location(τij_c.τ₃₃) == (Center, Center, Center)
    # off-diagonals are unaffected by `collocate_diagonals`
    @test (location(τij_c.τ₁₂), location(τij_c.τ₁₃), location(τij_c.τ₂₃)) ==
          (location(τij.τ₁₂),   location(τij.τ₁₃),   location(τij.τ₂₃))
    @allowscalar @test τij_c == StressTensor(model.grid, model.velocities...; collocate_diagonals=true) # field-based agrees
    for τᵢⱼ in τij_c
        @test Field(τᵢⱼ) isa Field # every component is computable
    end
    # (ℑu)² ≠ ℑ(u²): collocating a diagonal is a genuinely different computation, not a relocation.
    # The model's velocities here are zero, so verify on a noise-filled field instead.
    uₙ = XFaceField(model.grid); set!(uₙ, grid_noise)
    vₙ = YFaceField(model.grid); set!(vₙ, grid_noise)
    wₙ = ZFaceField(model.grid); set!(wₙ, grid_noise)
    τ_min = StressTensor(model.grid, uₙ, vₙ, wₙ; collocate_diagonals=false) # τ₁₁ = u²    at fcc
    τ_col = StressTensor(model.grid, uₙ, vₙ, wₙ; collocate_diagonals=true)  # τ₁₁ = (ℑu)² at ccc
    τ₁₁_min_at_ccc = Field(@at (Center, Center, Center) τ_min.τ₁₁)          # ℑ(u²)      at ccc
    @test interior(Field(τ_col.τ₁₁)) != interior(τ₁₁_min_at_ccc)

    # `dims` selects sub-dimensional stress tensors: τᵢⱼ is kept only if both i and j are in `dims`
    @test keys(StressTensor(model; dims=(1, 2, 3))) == keys(τij)
    @test keys(StressTensor(model; dims=(1, 2))) == (:τ₁₁, :τ₂₂, :τ₁₂)
    @test keys(StressTensor(model; dims=(1, 3))) == (:τ₁₁, :τ₃₃, :τ₁₃)
    @test keys(StressTensor(model; dims=(2, 3))) == (:τ₂₂, :τ₃₃, :τ₂₃)
    @test keys(StressTensor(model; dims=(1,)))   == (:τ₁₁,)
    @test keys(StressTensor(model; dims=(2,)))   == (:τ₂₂,)
    @test keys(StressTensor(model; dims=(3,)))   == (:τ₃₃,)
    @test keys(StressTensor(model; dims=(3, 1))) == (:τ₁₁, :τ₃₃, :τ₁₃) # order of `dims` doesn't matter

    # selected components are the very same KFOs as in the full tensor, and `dims` is forwarded
    τxz = StressTensor(model; dims=(1, 3))
    @allowscalar @test (τxz.τ₁₁, τxz.τ₃₃, τxz.τ₁₃) == (τij.τ₁₁, τij.τ₃₃, τij.τ₁₃)
    @allowscalar @test τxz == StressTensor(model.grid, model.velocities...; dims=(1, 3))

    # invalid `dims` are rejected
    @test_throws ArgumentError StressTensor(model; dims=(1, 4))
    @test_throws ArgumentError StressTensor(model; dims=(1, 1))
    @test_throws ArgumentError StressTensor(model; dims=())
    @test_throws ArgumentError StressTensor(model; dims=1)

    op = VorticityTensorModulus(model)
    @test op isa VorticityTensorModulus
    Ω = Field(op)
    @test all(interior(Ω) .≈ 0)

    Ωij = VorticityTensor(model)
    @test keys(Ωij) == (:Ω₁₂, :Ω₁₃, :Ω₂₃) # antisymmetric tensor: only off-diagonals, no diagonals
    @test all(Ωᵢⱼ -> Ωᵢⱼ isa VorticityTensor, Ωij) # every component is recognized by the type alias
    @test location(Ωij.Ω₁₂) == (Face, Face, Center)
    @test location(Ωij.Ω₁₃) == (Face, Center, Face)
    @test location(Ωij.Ω₂₃) == (Center, Face, Face)
    @allowscalar @test Ωij == VorticityTensor(model.grid, model.velocities...) # field-based constructor agrees
    for Ωᵢⱼ in Ωij
        @test all(interior(Field(Ωᵢⱼ)) .≈ 0)
    end

    # `dims` selects sub-dimensional vorticity tensors: Ωᵢⱼ is kept only if both i and j are in `dims`
    @test keys(VorticityTensor(model; dims=(1, 2, 3))) == keys(Ωij)
    @test keys(VorticityTensor(model; dims=(1, 2))) == (:Ω₁₂,)
    @test keys(VorticityTensor(model; dims=(1, 3))) == (:Ω₁₃,)
    @test keys(VorticityTensor(model; dims=(2, 3))) == (:Ω₂₃,)
    @test keys(VorticityTensor(model; dims=(3, 1))) == (:Ω₁₃,) # order of `dims` doesn't matter
    # every component couples two distinct directions, so a single-direction `dims` is empty
    @test keys(VorticityTensor(model; dims=(1,))) == ()
    @test keys(VorticityTensor(model; dims=(2,))) == ()
    @test keys(VorticityTensor(model; dims=(3,))) == ()

    # selected components are the very same KFOs as in the full tensor, and `dims` is forwarded
    Ωxz = VorticityTensor(model; dims=(1, 3))
    @allowscalar @test Ωxz.Ω₁₃ == Ωij.Ω₁₃
    @allowscalar @test Ωxz == VorticityTensor(model.grid, model.velocities...; dims=(1, 3))

    # invalid `dims` are rejected
    @test_throws ArgumentError VorticityTensor(model; dims=(1, 4))
    @test_throws ArgumentError VorticityTensor(model; dims=(1, 1))
    @test_throws ArgumentError VorticityTensor(model; dims=())
    @test_throws ArgumentError VorticityTensor(model; dims=1)

    op = QVelocityGradientTensorInvariant(model)
    @allowscalar @test op == Oceanostics.Q(model)
    @test op isa QVelocityGradientTensorInvariant
    q = Field(op)
    @test all(interior(q) .≈ 0)

    return nothing
end

function test_auxiliary_functions(model)
    set!(model, u=1, v=2)
    fields_without_means = perturbation_fields(model; u=1, v=2)
    @test all(Array(interior(fields_without_means.u)) .== 0)
    @test all(Array(interior(fields_without_means.v)) .== 0)
    @test fields_without_means.w === model.velocities.w # the diagnostic w on a HydrostaticFreeSurfaceModel

    # A perturbation's halos come from its own boundary conditions: zero flux by default, which copies
    # the interior, or those `perturbation_boundary_conditions` sets. A wall valued 1 over a zero
    # interior puts 2 in the halo.
    wall = (; u=FieldBoundaryConditions(bottom=ValueBoundaryCondition(1)))
    walled = perturbation_fields(model; u=1, perturbation_boundary_conditions=wall)
    @allowscalar @test fields_without_means.u[1, 1, 0] ≈ 0
    @allowscalar @test walled.u[1, 1, 0] ≈ 2
    @test_throws ArgumentError perturbation_fields(model; perturbation_boundary_conditions=wall) # no mean is removed from u

    # A mean is named after its velocity or tracer, so an uppercase `U` is an error, also where `fields`
    # has a `U`: the barotropic transport of a split-explicit free surface
    @test_throws ArgumentError perturbation_fields(model; U=1)
    if model isa HydrostaticFreeSurfaceModel
        split_explicit = HydrostaticFreeSurfaceModel(model.grid; free_surface=SplitExplicitFreeSurface(model.grid; substeps=10))
        @test haskey(fields(split_explicit), :U)
        @test_throws ArgumentError perturbation_fields(split_explicit; U=1)
    end
    return
end

"""
`u = (∂u/∂z) z` under a constant viscosity `ν` has `2νSᵢⱼSᵢⱼ = ν(∂u/∂z)²` away from the walls, where
the free-slip condition zeroes the shear on the boundary face, and the isotropic rate gets that exactly
from the face shears on either grid. With the horizontal mean of `u` passed as `U` no strain is left
away from the walls. Next to them the shear across the wall face comes from the halos of `u - U`, and
`compute!` of a reduced `Field` such as `U` leaves its halos unfilled, so those cells are left out too.
A closure that is not isotropic, or no closure, is rejected when the diagnostic is built.
"""
function test_isotropic_dissipation_rate(grid; model_type)
    ν = 1e-2; dudz = 2
    model = model_type(grid; closure=ScalarDiffusivity(; ν))
    set!(model, u=(x, y, z) -> dudz * z)

    ε = KineticEnergyIsotropicDissipationRate(model)
    @test ε isa KineticEnergyIsotropicDissipationRate
    k = 2:grid.Nz-1
    @test cpu_interior(ε)[:, :, k] ≈ fill(ν * dudz^2, grid.Nx, grid.Ny, length(k))

    U = Field(Average(model.velocities.u, dims=(1, 2)))
    @test maximum(abs, cpu_interior(KineticEnergyIsotropicDissipationRate(model; U))[:, :, k]) < 1e-12 * ν * dudz^2

    @test_throws ArgumentError KineticEnergyIsotropicDissipationRate(model; location=(Face, Center, Center))
    @test_throws ErrorException KineticEnergyIsotropicDissipationRate(model_type(grid))
    for closure in (HorizontalScalarDiffusivity(; ν), VerticalScalarDiffusivity(; ν),
                    (ScalarDiffusivity(; ν), HorizontalScalarDiffusivity(; ν)))
        @test_throws ErrorException KineticEnergyIsotropicDissipationRate(model_type(grid; closure))
    end

    return nothing
end

"""
Every isotropic closure in `closures` builds the isotropic dissipation rate through both signatures,
with and without a mean removed, and the two agree.
"""
function test_isotropic_dissipation_rate_signatures(grid; model_type, closure)
    model = model_type(grid; closure, buoyancy=BuoyancyTracer(), tracers=:b)
    model.closure isa AbstractScalarDiffusivity{<:Any, <:ThreeDimensionalFormulation} || return nothing
    set!(model, u=grid_noise, v=grid_noise, b=grid_noise)

    u, v, w = model.velocities
    U = Field(Average(u, dims=(2, 3)))
    for means in ((;), (; U))
        ε = KineticEnergyIsotropicDissipationRate(model; means...)
        ε_full = KineticEnergyIsotropicDissipationRate(u, v, w, model.closure, model.closure_fields, fields(model),
                                                       model.clock; means...)
        @test ε isa KineticEnergyIsotropicDissipationRate
        @test all(isfinite, cpu_interior(ε))
        @test cpu_interior(ε) ≈ cpu_interior(ε_full)
    end

    return nothing
end
#---

@testset "Flow diagnostics tests" begin
    @info "  Testing flow diagnostics"
    for (grid_class, grid) in zip(keys(grids), values(grids))
        @info "    with $grid_class"
        for model_type in model_types
            @info "      with $model_type"
            model = model_type(grid; velocity_model_kwargs...)

            @info "          Testing auxiliary functions"
            test_auxiliary_functions(model)

            @info "          Testing velocity-only diagnostics"
            test_velocity_only_flow_diagnostics(model)

            @info "          Testing the isotropic dissipation rate"
            test_isotropic_dissipation_rate(grid; model_type)

            for closure in closures
                @info "          Testing the isotropic dissipation rate with closure $(summary(closure))"
                test_isotropic_dissipation_rate_signatures(grid; model_type, closure)
            end
        end
    end
end
