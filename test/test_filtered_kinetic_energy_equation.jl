using Test
import Logging
using CUDA: has_cuda_gpu
using Oceananigans
using Oceananigans.Fields: location
using Oceananigans.AbstractOperations: compute_at!

using Oceanostics
using Oceanostics: subfilter_stress_tensor, KineticEnergyCrossScaleFlux, GaussianFilter
using Oceanostics: FilteredKineticEnergyDissipationRate, KineticEnergyDissipationRate
using Oceanostics: StressTensor, StrainRateTensor

# Common test utilities: `arch`, the closures and the interior-array helpers
include("test_utils.jl")

# Interpolate any operation to cell centers, the location where the flux is contracted.
center(x) = @at (Center, Center, Center) x

#+++ Test functions
function test_subfilter_stress_tensor(model, filt)
    grid = model.grid
    τ = subfilter_stress_tensor(model, filt)
    @test keys(τ) == (:τ₁₁, :τ₂₂, :τ₃₃, :τ₁₂, :τ₁₃, :τ₂₃)

    # each component lives at the same location as the corresponding `StressTensor` component
    ref = StressTensor(grid, model.velocities...)
    for k in keys(τ)
        @test location(τ[k]) == location(ref[k])
    end
    for τᵢⱼ in τ
        @test Field(τᵢⱼ) isa Field # every component is computable
    end

    # `collocate_diagonals` is forwarded to `StressTensor`: diagonals move to ccc, off-diagonals stay
    τc = subfilter_stress_tensor(model, filt; collocate_diagonals=true)
    @test location(τc.τ₁₁) == (Center, Center, Center)
    @test location(τc.τ₂₂) == (Center, Center, Center)
    @test location(τc.τ₃₃) == (Center, Center, Center)
    @test (location(τc.τ₁₂), location(τc.τ₁₃), location(τc.τ₂₃)) ==
          (location(τ.τ₁₂),  location(τ.τ₁₃),  location(τ.τ₂₃))

    # `dims` selects sub-dimensional tensors, exactly like `StressTensor`
    @test keys(subfilter_stress_tensor(model, filt; dims=(1, 3))) == (:τ₁₁, :τ₃₃, :τ₁₃)
    @test keys(subfilter_stress_tensor(model, filt; dims=(2,)))   == (:τ₂₂,)

    # invalid `dims` are rejected
    @test_throws ArgumentError subfilter_stress_tensor(model, filt; dims=(1, 4))
    @test_throws ArgumentError subfilter_stress_tensor(model, filt; dims=())
    return nothing
end

# Build Πₖ = -τᵢⱼ S̄ᵢⱼ by hand from the same building blocks and check the module reproduces it. This
# guards the wiring of the contraction: the right components, the ×2 on off-diagonals, and the sign.
function test_cross_scale_ke_flux_matches_manual(model, filt)
    grid = model.grid
    u, v, w = model.velocities
    ū = Field(filt(u)); v̄ = Field(filt(v)); w̄ = Field(filt(w))

    full     = StressTensor(grid, u, v, w)    # uⁱuʲ
    filtered = StressTensor(grid, ū, v̄, w̄)    # ūⁱūʲ
    sub(f, c) = Field(filt(Field(f))) - c     # filter(uⁱuʲ) - ūⁱūʲ
    τ₁₁ = sub(full.τ₁₁, filtered.τ₁₁); τ₂₂ = sub(full.τ₂₂, filtered.τ₂₂); τ₃₃ = sub(full.τ₃₃, filtered.τ₃₃)
    τ₁₂ = sub(full.τ₁₂, filtered.τ₁₂); τ₁₃ = sub(full.τ₁₃, filtered.τ₁₃); τ₂₃ = sub(full.τ₂₃, filtered.τ₂₃)

    S̄ = StrainRateTensor(grid, ū, v̄, w̄)
    Π_manual = -(center(τ₁₁) * center(S̄.S₁₁) + center(τ₂₂) * center(S̄.S₂₂) + center(τ₃₃) * center(S̄.S₃₃) +
                 2center(τ₁₂) * center(S̄.S₁₂) + 2center(τ₁₃) * center(S̄.S₁₃) + 2center(τ₂₃) * center(S̄.S₂₃))

    Π = KineticEnergyCrossScaleFlux(model, filt)
    @test location(Π) == (Center, Center, Center)
    @test interior(Field(Π)) ≈ interior(Field(Π_manual))

    # the flux is a single KernelFunctionOperation with a custom display (cf. PR #250): the two-arg
    # `show` is a one-line summary, while the three-arg `MIME"text/plain"` show adds the `computes:` line
    @test Π isa KineticEnergyCrossScaleFlux
    @test occursin("KineticEnergyCrossScaleFlux", sprint(show, Π))
    @test occursin("computes:", sprint(show, MIME("text/plain"), Π))

    # reachable by the short name FilteredKineticEnergyEquation.CrossScaleFlux too (same type alias)
    @test FilteredKineticEnergyEquation.CrossScaleFlux === KineticEnergyCrossScaleFlux
    @test FilteredKineticEnergyEquation.CrossScaleFlux(model, filt) isa KineticEnergyCrossScaleFlux

    # the flux is a budget term and always sums every term of that budget, so it takes no `dims`
    @test_throws MethodError KineticEnergyCrossScaleFlux(model, filt; dims=(1, 2))
    return nothing
end

# On a grid with a `Flat` direction the terms with a derivative along it vanish, and with no flow along
# it so do that direction's other terms. The nine-term flux is then the contraction over the two
# directions the flow lives in, which is how the two-dimensional examples use it.
function test_cross_scale_ke_flux_on_flat_grids()
    filt = ψ -> GaussianFilter(ψ; dims=1, σ=0.1)
    cases = (((Periodic, Periodic, Flat), (1, 2), (:u, :v)),   # topology, directions and velocities of the flow
             ((Periodic, Flat, Bounded),  (1, 3), (:u, :w)))
    for (topology, dims, in_plane) in cases
        grid = RectilinearGrid(arch, size=(8, 8), extent=(1, 1), topology=topology)
        model = NonhydrostaticModel(grid)
        set!(model; NamedTuple{in_plane}(((ξ, η) -> randn(), (ξ, η) -> randn()))...)

        ū, v̄, w̄ = map(velocity -> Field(filt(velocity)), values(model.velocities))
        τ = subfilter_stress_tensor(model, filt; dims)       # two diagonals, then the off-diagonal
        S̄ = StrainRateTensor(grid, ū, v̄, w̄; dims)
        Π_in_plane = cpu_interior(-sum(weight * center(τᵢⱼ) * center(S̄ᵢⱼ) for (weight, τᵢⱼ, S̄ᵢⱼ) in zip((1, 1, 2), τ, S̄)))

        @test maximum(abs, Π_in_plane) > 0
        @test cpu_interior(KineticEnergyCrossScaleFlux(model, filt)) ≈ Π_in_plane
    end
    return nothing
end

# The Gaussian convenience method must reproduce the explicit filter-factory call with matching kwargs.
function test_convenience_method(model)
    σ = 0.12
    filt = ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ, boundary=:shrink) # :shrink is the convenience default
    @test keys(subfilter_stress_tensor(model; σ)) == keys(subfilter_stress_tensor(model, filt))
    @test interior(Field(KineticEnergyCrossScaleFlux(model; σ))) ≈
          interior(Field(KineticEnergyCrossScaleFlux(model, filt)))

    # Passing `dims` warns that it now only sets the filter directions, since it used to select the
    # terms of the flux too (#342)
    @test_logs (:warn, r"only selects the directions") match_mode=:any KineticEnergyCrossScaleFlux(model; σ, dims=(1, 2, 3))
    @test_logs min_level=Logging.Warn KineticEnergyCrossScaleFlux(model; σ)
    return nothing
end

# A uniform flow uⁱ = const has filter(uⁱuʲ) = ūⁱūʲ and ∂ūⁱ = 0, so both the subfilter stress and the
# cross-scale flux vanish identically.
function test_uniform_flow_vanishes(grid, filt; U=2, V=-3)
    model = NonhydrostaticModel(grid)
    set!(model, u=U, v=V) # w ≡ 0; a uniform horizontal flow is divergence-free

    τ = subfilter_stress_tensor(model, filt)
    for τᵢⱼ in τ
        @test all(abs.(interior(Field(τᵢⱼ))) .< 1e-10)
    end
    @test all(abs.(interior(Field(KineticEnergyCrossScaleFlux(model, filt)))) .< 1e-10)
    return nothing
end

# A reusable filter object (the documented idiom, `GaussianFilter(; …)`) can be passed directly as
# `filter`, giving the same result as an equivalent field-first closure.
function test_reusable_filter_object(model)
    reusable = GaussianFilter(; dims=(1, 2, 3), σ=0.1, boundary=:edge)
    closure  = ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ=0.1, boundary=:edge)
    @test keys(subfilter_stress_tensor(model, reusable)) == keys(subfilter_stress_tensor(model, closure))
    @test interior(Field(KineticEnergyCrossScaleFlux(model, reusable))) ≈
          interior(Field(KineticEnergyCrossScaleFlux(model, closure)))
    return nothing
end

# eₖˡ = ½ūᵢūᵢ must equal `KineticEnergy` evaluated on the hand-filtered velocities, and carry its own type.
function test_filtered_kinetic_energy(model, filt)
    u, v, w = model.velocities
    ū = Field(filt(u)); v̄ = Field(filt(v)); w̄ = Field(filt(w))
    ref = Oceanostics.KineticEnergy(model, ū, v̄, w̄)

    eₖˡ = FilteredKineticEnergy(model, filt)
    @test location(eₖˡ) == (Center, Center, Center)
    @test interior(Field(eₖˡ)) ≈ interior(Field(ref))

    # its own type/display, distinct from the unfiltered `KineticEnergy`
    @test eₖˡ isa FilteredKineticEnergy
    @test occursin("FilteredKineticEnergy", sprint(show, eₖˡ))
    @test occursin("computes:", sprint(show, MIME("text/plain"), eₖˡ))

    # the Gaussian convenience method reproduces the explicit filter-factory call
    σ = 0.12
    filt2 = ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ, boundary=:shrink) # :shrink is the convenience default
    @test interior(Field(FilteredKineticEnergy(model; σ))) ≈
          interior(Field(FilteredKineticEnergy(model, filt2)))
    return nothing
end

# The diagnostic holds internally materialized filtered `Field`s; recomputing it at a new time — as an
# `OutputWriter` does each output — must reflect the updated flow, not stay frozen at construction.
function test_recomputes_on_evolution(model, filt)
    Πf = Field(KineticEnergyCrossScaleFlux(model, filt))
    compute_at!(Πf, 0.0)
    snapshot = Array(interior(Πf))

    set!(model, u=(x, y, z) -> 2randn(), v=(x, y, z) -> 2randn(), w=(x, y, z) -> 2randn())
    compute_at!(Πf, 1.0)

    fresh = Field(KineticEnergyCrossScaleFlux(model, filt))
    compute_at!(fresh, 2.0)

    @test !(Array(interior(Πf)) ≈ snapshot)   # tracked the change in the flow
    @test interior(Πf) ≈ interior(fresh)      # equals a flux built fresh on the new state
    return nothing
end

# Filtered dissipation εₖˡ = -∂ⱼūᵢ·filter(τᵢⱼ(u)). On a periodic grid with constant ν the filter
# commutes with the (linear) viscous flux, so filter(τᵢⱼ(u)) = τᵢⱼ(ū) and εₖˡ equals the KE dissipation of
# the filtered flow. That reference is built from the existing `KineticEnergyDissipationRate` via its
# perturbation mechanism, with the mean set to the subfilter part `u - ū` so it dissipates exactly ūᵢ.
# (This requires the periodic grid; on a bounded grid the two flux orderings differ near the boundary.)
function test_filtered_dissipation_matches_filtered_flow(model, filt)
    u, v, w = model.velocities
    ū = Field(filt(u)); v̄ = Field(filt(v)); w̄ = Field(filt(w))

    ε     = FilteredKineticEnergyDissipationRate(model, filt)
    ε_ref = KineticEnergyDissipationRate(model; U=Field(u - ū), V=Field(v - v̄), W=Field(w - w̄))

    @test location(ε) == (Center, Center, Center)
    @test interior(Field(ε)) ≈ interior(Field(ε_ref))

    # its own type/display, distinct from KineticEnergyDissipationRate even though it reuses the contraction
    @test ε isa FilteredKineticEnergyDissipationRate
    @test !(ε isa KineticEnergyDissipationRate)
    @test occursin("FilteredKineticEnergyDissipationRate", sprint(show, ε))
    @test occursin("computes:", sprint(show, MIME("text/plain"), ε))

    # reachable by the short name FilteredKineticEnergyEquation.DissipationRate (same alias)
    @test FilteredKineticEnergyEquation.DissipationRate === FilteredKineticEnergyDissipationRate
    @test FilteredKineticEnergyEquation.DissipationRate(model, filt) isa FilteredKineticEnergyDissipationRate
    return nothing
end

# The Gaussian convenience method must reproduce the explicit filter-factory call with matching kwargs.
function test_filtered_dissipation_convenience(model)
    σ = 0.12
    filt = ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ, boundary=:shrink) # :shrink is the convenience default
    @test interior(Field(FilteredKineticEnergyDissipationRate(model; σ))) ≈
          interior(Field(FilteredKineticEnergyDissipationRate(model, filt)))
    return nothing
end

# A model with no closure has no viscous flux to filter, which the constructor says up front instead of
# failing with a `MethodError` from inside the flux kernel.
function test_filtered_dissipation_needs_a_closure(model, filt)
    @test_throws "no closure" FilteredKineticEnergyDissipationRate(model, filt)
    return nothing
end

# A uniform flow has S̄ᵢⱼ ≡ 0, so the filtered-flow dissipation vanishes identically.
function test_filtered_dissipation_uniform_vanishes(grid, filt; ν=1e-3, U=2, V=-3)
    model = NonhydrostaticModel(grid; closure=ScalarDiffusivity(; ν))
    set!(model, u=U, v=V) # w ≡ 0; a uniform horizontal flow is divergence-free
    @test all(abs.(interior(Field(FilteredKineticEnergyDissipationRate(model, filt)))) .< 1e-10)
    return nothing
end

# Holds materialized filtered `Field`s — recomputing at a new time must reflect the new flow, not stay
# frozen. The filtered velocities and the filtered fluxes sit in NamedTuple arguments, so this also
# checks that `compute_at!` refreshes them through those NamedTuples.
function test_filtered_dissipation_recomputes(model, filt)
    εf = Field(FilteredKineticEnergyDissipationRate(model, filt))
    compute_at!(εf, 0.0)
    snapshot = Array(interior(εf))

    set!(model, u=(x, y, z) -> 2randn(), v=(x, y, z) -> 2randn(), w=(x, y, z) -> 2randn())
    compute_at!(εf, 1.0)

    fresh = Field(FilteredKineticEnergyDissipationRate(model, filt))
    compute_at!(fresh, 2.0)

    @test !(Array(interior(εf)) ≈ snapshot)   # tracked the change in the flow
    @test interior(εf) ≈ interior(fresh)      # equals a dissipation built fresh on the new state
    return nothing
end

# A hydrostatic model steps u and v only, so its flux is -τᵢⱼ∂ⱼūᵢ with i over u and v and j over all three
# directions (#342): the strain contraction of the horizontal block plus the column -τᵢ₃∂zūᵢ. The column
# is built here from interior arrays, each product formed on the edge τᵢ₃ lives on and averaged onto the
# centres by hand, so this checks where the product is formed as well as which terms enter.
function test_hydrostatic_cross_scale_ke_flux(model, filt)
    grid = model.grid
    u, v, w = model.velocities
    ū = Field(filt(u)); v̄ = Field(filt(v)); w̄ = Field(filt(w))

    full     = StressTensor(grid, u, v, w)
    filtered = StressTensor(grid, ū, v̄, w̄)
    sub(f, c) = Field(filt(Field(f))) - c
    τ₁₁ = sub(full.τ₁₁, filtered.τ₁₁); τ₂₂ = sub(full.τ₂₂, filtered.τ₂₂); τ₁₂ = sub(full.τ₁₂, filtered.τ₁₂)
    τ₁₃ = sub(full.τ₁₃, filtered.τ₁₃); τ₂₃ = sub(full.τ₂₃, filtered.τ₂₃)

    S̄ = StrainRateTensor(grid, ū, v̄, w̄; dims=(1, 2))
    Π_horizontal = cpu_interior(-(center(τ₁₁) * center(S̄.S₁₁) + center(τ₂₂) * center(S̄.S₂₂) + 2center(τ₁₂) * center(S̄.S₁₂)))
    Π_vertical   = -(ℑz_to_centers(ℑx_to_centers(cpu_interior(τ₁₃) .* cpu_interior(∂z(ū)))) .+
                     ℑz_to_centers(ℑy_to_centers(cpu_interior(τ₂₃) .* cpu_interior(∂z(v̄)))))

    @test maximum(abs, cpu_interior(w)) > 0   # the diagnosed w advects u and v across scales
    @test maximum(abs, Π_vertical) > 0
    @test cpu_interior(KineticEnergyCrossScaleFlux(model, filt)) ≈ Π_horizontal .+ Π_vertical
    return nothing
end

# A filter that is numerically the identity (σ ≪ Δx truncated at N=3) turns each filtered diagnostic into
# its full-field counterpart. On a hydrostatic model that holds only if both leave out the `w` row (#330).
# The flux is compared with zero to a tolerance, since GPU kernels fuse multiply-subtract pairs into
# FMAs, which can leave a round-off error where the CPU gives an exact zero.
function test_hydrostatic_identity_filter(model)
    identity_filter = ψ -> GaussianFilter(ψ; dims=(1, 2), σ=1e-4, N=3)
    @test cpu_interior(FilteredKineticEnergy(model, identity_filter)) ≈ cpu_interior(Oceanostics.KineticEnergy(model))
    @test cpu_interior(FilteredKineticEnergyDissipationRate(model, identity_filter)) ≈
          cpu_interior(KineticEnergyDissipationRate(model))
    @test all(abs.(cpu_interior(KineticEnergyCrossScaleFlux(model, identity_filter))) .< 1e-10)
    return nothing
end
#---

@testset "Filtered kinetic energy equation" begin
    @info "  Testing filtered kinetic energy diagnostics"
    grid = RectilinearGrid(arch, size=(8, 8, 8), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    model = NonhydrostaticModel(grid)
    set!(model, u=(x, y, z) -> randn(), v=(x, y, z) -> randn(), w=(x, y, z) -> randn())

    filt = ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ=0.1, boundary=:edge)

    @info "    Subfilter stress tensor"
    test_subfilter_stress_tensor(model, filt)

    @info "    Cross-scale KE flux matches manual contraction"
    test_cross_scale_ke_flux_matches_manual(model, filt)

    @info "    Gaussian convenience method"
    test_convenience_method(model)

    @info "    Uniform flow vanishes"
    test_uniform_flow_vanishes(grid, ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ=0.1, boundary=:edge))

    @info "    Reusable filter object as `filter`"
    test_reusable_filter_object(model)

    @info "    Cross-scale KE flux on grids with a Flat direction"
    test_cross_scale_ke_flux_on_flat_grids()

    @info "    Filtered kinetic energy eₖˡ = ½ūᵢūᵢ"
    test_filtered_kinetic_energy(model, filt)

    @info "    Recomputes as the flow evolves"
    test_recomputes_on_evolution(model, filt)

    @info "    Filtered-flow KE dissipation needs a closure"
    test_filtered_dissipation_needs_a_closure(model, filt)

    # The filtered dissipation contracts the filtered velocity gradient with the *filtered* full-flow
    # viscous flux. A fully periodic grid (so the filter commutes with the constant-ν flux) plus a
    # dissipative closure lets the match test compare against KineticEnergyDissipationRate of the filtered
    # flow exactly.
    @info "    Filtered-flow KE dissipation"
    grid_periodic = RectilinearGrid(arch, size=(8, 8, 8), extent=(1, 1, 1), topology=(Periodic, Periodic, Periodic))
    model_ν = NonhydrostaticModel(grid_periodic; closure=ScalarDiffusivity(ν=1e-3))
    set!(model_ν, u=(x, y, z) -> randn(), v=(x, y, z) -> randn(), w=(x, y, z) -> randn())
    test_filtered_dissipation_matches_filtered_flow(model_ν, filt)
    test_filtered_dissipation_convenience(model_ν)
    test_filtered_dissipation_uniform_vanishes(grid_periodic, ψ -> GaussianFilter(ψ; dims=(1, 2, 3), σ=0.1))
    test_filtered_dissipation_recomputes(model_ν, filt) # mutates model_ν; keep last

    # A hydrostatic model has no `w` row, while its diagnosed `w` still advects `u` and `v`
    @info "    Hydrostatic model: cross-scale flux and the `w` row"
    hydrostatic = HydrostaticFreeSurfaceModel(grid; closure=first(closures), buoyancy=BuoyancyTracer(), tracers=:b)
    set!(hydrostatic, u=(x, y, z) -> randn(), v=(x, y, z) -> randn())
    test_hydrostatic_cross_scale_ke_flux(hydrostatic, ψ -> GaussianFilter(ψ; dims=(1, 2), σ=0.1))
    test_hydrostatic_identity_filter(hydrostatic)
end
