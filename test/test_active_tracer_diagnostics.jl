using Test
using CUDA: @allowscalar
using Oceananigans: fill_halo_regions!
using Oceananigans.AbstractOperations: AbstractOperation
using Oceananigans.Grids: znode
using Oceananigans.Models: buoyancy_operation
using SeawaterPolynomials: BoussinesqEquationOfState, ρ′
using SeawaterPolynomials.SecondOrderSeawaterPolynomials: LinearRoquetSeawaterPolynomial

using Oceanostics
using Oceanostics: get_coriolis_frequency_components

# Include common test utilities
include("test_utils.jl")

LinearBuoyancyForce = Union{BuoyancyTracer, SeawaterBuoyancy{<:Any, <:LinearEquationOfState}}

# Use extended buoyancy formulations for this test
buoyancy_formulations = extended_buoyancy_formulations

#+++ Test functions
function test_buoyancy_diagnostics(model)
    u, v, w = model.velocities

    N² = 1e-5;
    S = 1e-3;
    shear(x, y, z) = S*z + S*y;
    set!(model, u=shear)

    if model.buoyancy != nothing && model.buoyancy.formulation isa SeawaterBuoyancy{<:Any, <:LinearEquationOfState}
        g = model.buoyancy.formulation.gravitational_acceleration
        α = model.buoyancy.formulation.equation_of_state.thermal_expansion
        stratification_T(x, y, z) = N² * z / (g * α)
        set!(model, T=stratification_T)

    else
        stratification_b(x, y, z) = N² * z
        set!(model, b=stratification_b)
    end

    fx, fy, fz = get_coriolis_frequency_components(model)
    if model.buoyancy != nothing && model.buoyancy.formulation isa LinearBuoyancyForce

        Ri = GradientRichardsonNumber(model)
        @test Ri isa GradientRichardsonNumber
        Ri_field = Field(Ri)
        @test Ri_field isa Field
        @test Array(interior(Ri_field))[3, 3, 3] ≈ N² / S^2

        b = buoyancy_operation(model)
        Ri = GradientRichardsonNumber(model, u, v, w, b)
        @test Ri isa GradientRichardsonNumber
        Ri_field = Field(Ri)
        @test Ri_field isa Field
        @test Array(interior(Ri_field))[3, 3, 3] ≈ N² / S^2

    else
        b = model.tracers.b # b in this case is passive
    end

    if model.buoyancy != nothing && model.buoyancy.formulation isa SeawaterBuoyancy{<:Any, <:LinearEquationOfState}
        EPV = ErtelPotentialVorticity(model, tracer_name = :T)
        @test EPV isa ErtelPotentialVorticity
        EPV_field = Field(EPV)
        @test EPV_field isa Field
        @test Array(interior(EPV_field))[3, 3, 3] ≈ N² * (fz - S) / (g * α)

    else
        EPV = ErtelPotentialVorticity(model)
        @test EPV isa ErtelPotentialVorticity
        EPV_field = Field(EPV)
        @test EPV_field isa Field
        @test Array(interior(EPV_field))[3, 3, 3] ≈ N² * (fz - S)
    end

    EPV = ErtelPotentialVorticity(model, u, v, w, b, model.coriolis)
    @test EPV isa ErtelPotentialVorticity
    EPV_field = Field(EPV)
    @test EPV_field isa Field
    @test Array(interior(EPV_field))[3, 3, 3] ≈ N² * (fz - S)

    PVtw = ErtelPotentialVorticity(model; thermal_wind = true)
    @test PVtw isa ThermalWindPotentialVorticity
    @test PVtw isa ErtelPotentialVorticity
    @test Field(PVtw) isa Field

    PVtw = ErtelPotentialVorticity(model, u, v, b, FPlane(f=1e-4))
    @test PVtw isa ThermalWindPotentialVorticity
    @test PVtw isa ErtelPotentialVorticity
    @test Field(PVtw) isa Field

    @test_throws ArgumentError ErtelPotentialVorticity(model, u, v, b, FPlane(f=1e-4); thermal_wind = false)

    DEPV = DirectionalErtelPotentialVorticity(model, (0, 0, 1))
    @test DEPV isa DirectionalErtelPotentialVorticity
    @test Field(DEPV) isa Field

    DEPV = DirectionalErtelPotentialVorticity(model, (0, 0, 1), u, v, w, b, model.coriolis)
    @test DEPV isa DirectionalErtelPotentialVorticity
    @test Field(DEPV) isa Field

    # Veering shear (#304): `u` constant and `v` linear in z turns the shear vector with height, so
    # the vector shear is exactly S² while the shear of the speed is not. Sets velocities, so last.
    if model.buoyancy != nothing && model.buoyancy.formulation isa LinearBuoyancyForce
        U₀ = 1e-2
        set!(model, u = (x, y, z) -> U₀, v = (x, y, z) -> S * z)

        Ri_field = Field(GradientRichardsonNumber(model))
        @test Array(interior(Ri_field))[3, 3, 3] ≈ N² / S^2

        # Gravity along -x exercises the tilted branch: `u` is then the vertical component, so its
        # shear must cancel out. `w` is passed as zero so `v` alone carries the horizontal shear.
        if model.buoyancy.formulation isa BuoyancyTracer
            A = 3S
            set!(model, u = (x, y, z) -> A * x, v = (x, y, z) -> S * x, b = (x, y, z) -> N² * x)

            Ri_tilted = GradientRichardsonNumber(model, u, v, ZFaceField(model.grid), model.tracers.b, (1, 0, 0))
            @test Array(interior(Field(Ri_tilted)))[3, 3, 3] ≈ N² / S^2 # not N² / (A² + S²)
        end
    end

    return nothing
end

function test_tracer_diagnostics(model)
    χ = TracerVarianceEquation.TracerVarianceDissipationRate(model, :b)
    χ_field = Field(χ)
    @test χ isa TracerVarianceEquation.DissipationRate
    @test χ isa TracerVarianceDissipationRate
    @test χ_field isa Field

    b̄ = Field(Average(model.tracers.b, dims=(1,2)))
    b′ = model.tracers.b - b̄
    χ = TracerVarianceEquation.TracerVarianceDissipationRate(model, :b, tracer=b′)
    χ_field = Field(χ)
    @test χ isa TracerVarianceEquation.DissipationRate
    @test χ isa TracerVarianceDissipationRate
    @test χ_field isa Field

    χ = TracerVarianceEquation.TracerVarianceDiffusion(model, :b)
    χ_field = Field(χ)
    @test χ isa TracerVarianceEquation.Diffusion
    @test χ isa TracerVarianceDiffusion
    @test χ_field isa Field

    set!(model, u = (x, y, z) -> z, v = grid_noise, w = grid_noise, b = grid_noise)
    ε̄ₚ = Field(Average(TracerVarianceEquation.TracerVarianceDissipationRate(model, :b)))
    ε̄ₚ₂ = Field(Average(TracerVarianceEquation.TracerVarianceDiffusion(model, :b)))
    @test ≈(Array(interior(ε̄ₚ, 1, 1, 1)), Array(interior(ε̄ₚ₂, 1, 1, 1)), rtol=1e-12, atol=2*eps())

    if model isa NonhydrostaticModel
        χ = TracerVarianceEquation.TracerVarianceTendency(model, :b)
        χ_field = Field(χ)
        @test χ isa TracerVarianceEquation.Tendency
        @test χ isa TracerVarianceTendency
        @test χ_field isa Field

        ∂ₜc² = Field(Average(TracerVarianceEquation.TracerVarianceTendency(model, :b)))
    end

    return nothing
end

function test_mixed_layer_depth(grid, buoyancy; zₘₓₗ = 0.5, δb = -1e-4 * Oceananigans.defaults.gravitational_acceleration, naive_thermal_expansion=0.000167)
    density_is_defined = (!(buoyancy isa BuoyancyTracer)) && (buoyancy.equation_of_state isa BoussinesqEquationOfState)
    ∂z_b = - δb / zₘₓₗ

    if buoyancy isa BuoyancyTracer
        boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); top = GradientBoundaryCondition(∂z_b))
        C = (; b = CenterField(grid; boundary_conditions))

    else
        g = buoyancy.gravitational_acceleration
        ∂z_T = ∂z_b / (g * naive_thermal_expansion)

        boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); top = GradientBoundaryCondition(∂z_T))
        C = (; T = CenterField(grid; boundary_conditions), S = CenterField(grid))
    end

    # Missing criterion arguments must throw at construction time rather than return a broken operation
    @test_throws ArgumentError MixedLayerDepth(grid; criterion = BuoyancyAnomalyCriterion(δb))
    @test_throws ArgumentError MixedLayerDepth(grid; criterion = DensityAnomalyCriterion())

    mld_b = MixedLayerDepth(grid, buoyancy, C; criterion = BuoyancyAnomalyCriterion(δb))

    if density_is_defined
        ρᵣ = buoyancy.equation_of_state.reference_density
        δρ = - δb * ρᵣ / g

        criterion = DensityAnomalyCriterion(buoyancy; threshold = convert(eltype(grid), δρ))
        mld_ρ = MixedLayerDepth(grid, buoyancy, C; criterion)
    end 

    @allowscalar @test isinf(mld_b[1, 1])
    density_is_defined && (@allowscalar @test isinf(mld_ρ[1, 1]))

    if buoyancy isa BuoyancyTracer
        set!(C.b, (x, y, z) -> z * ∂z_b)
    else
        set!(C.T, (x, y, z) -> z * ∂z_T + 10)
        set!(C.S, 35) # TEOS10SeawaterPolynomial doesn't seem to like it when this is zero
    end

    fill_halo_regions!(C)

    @allowscalar @test isapprox(mld_b[1, 1], -zₘₓₗ + znode(1, 1, grid.Nz+1, grid, Center(), Center(), Face()), atol=0.02) # high tollerance from the approximation in ∂z_T
    density_is_defined && (@allowscalar @test isapprox(mld_ρ[1, 1], -zₘₓₗ + znode(1, 1, grid.Nz+1, grid, Center(), Center(), Face()), atol=0.02)) # high tollerance from the approximation in ∂z_T
end

# ϕ / ρᵣ of mixing the top `d` of a column, from its definition: ∫ (b - b̄) (z - zₜ) dz over the
# layer, integrated exactly through cells of uniform buoyancy `b` between the faces `zᶠ`, both from
# the bottom up
function potential_energy_anomaly(b, zᶠ, d)
    zₜ = zᶠ[end]
    ∫b = ∫bz = zero(d)
    for k in length(b):-1:1
        z⁻, z⁺ = max(zᶠ[k], zₜ - d), zᶠ[k+1]
        z⁻ < z⁺ || break
        ∫b  += b[k] * (z⁺ - z⁻)
        ∫bz += b[k] * ((z⁺ - zₜ)^2 - (z⁻ - zₜ)^2) / 2
    end
    return ∫bz + ∫b * d / 2 # ∫ b (z - zₜ) dz - b̄ ∫ (z - zₜ) dz, with b̄ = ∫b / d
end

# The depth below the top at which `potential_energy_anomaly` reaches `target`, by bisection
function depth_from_definition(b, zᶠ, target)
    lo, hi = zero(target), zᶠ[end] - zᶠ[1]
    for _ in 1:200
        mid = (lo + hi) / 2
        potential_energy_anomaly(b, zᶠ, mid) < target ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# The buoyancy of each cell of the first column with its density evaluated at z = 0, on the CPU
column_buoyancy(::BuoyancyTracer, C) = cpu_interior(C.b)[1, 1, :]

function column_buoyancy(buoyancy::SeawaterBuoyancy, C)
    T, S = cpu_interior(C.T)[1, 1, :], cpu_interior(C.S)[1, 1, :]
    eos, g = buoyancy.equation_of_state, buoyancy.gravitational_acceleration
    eos isa BoussinesqEquationOfState && return - g .* ρ′.(T, S, 0.0, Ref(eos)) ./ eos.reference_density
    return g .* (eos.thermal_expansion .* T .- eos.haline_contraction .* S)
end

# Tracers that stratify the column with about `N²` (exactly with a `BuoyancyTracer`), from a
# temperature `T₀` at z = 0: the buoyancy is `N² * profile(z)`, which is linear by default
function set_stratification!(C, buoyancy; N², T₀ = 10, profile = identity)
    if buoyancy isa BuoyancyTracer
        set!(C.b, (x, y, z) -> N² * profile(z))
    else
        ∂z_T = N² / (buoyancy.gravitational_acceleration * 2e-4)
        set!(C.T, (x, y, z) -> T₀ + ∂z_T * profile(z))
        set!(C.S, 35)
    end
    return nothing
end

# Three uniform cells over a stratified layer. The buoyancy and density thresholds are the same test in
# different units, so they must find the same base. The linear profile of `test_mixed_layer_depth`
# cannot tell whether they do: a scan that stops at the wrong cell still extrapolates to the right depth (#351).
function test_thresholds_below_a_mixed_layer(grid, buoyancy; N² = 1e-3)
    C = buoyancy isa BuoyancyTracer ? (; b = CenterField(grid)) : (; T = CenterField(grid), S = CenterField(grid))

    # With the kink at a cell center, interpolating between the centers below it is exact
    zᶜ = Array(znodes(grid, Center()))
    z_kink = zᶜ[end-2]
    z_base = (zᶜ[end-3] + zᶜ[end-4]) / 2
    set_stratification!(C, buoyancy; N², profile = z -> min(z - z_kink, 0))
    fill_halo_regions!(C)

    δb = N² * (z_base - z_kink)
    ρᵣ, g = 1020.0, Oceananigans.defaults.gravitational_acceleration
    base(criterion) = cpu_interior(MixedLayerDepth(grid, buoyancy, C; criterion))[1, 1, 1]

    @test base(DensityAnomalyCriterion(ρᵣ, g, -ρᵣ * δb / g)) ≈ base(BuoyancyAnomalyCriterion(δb))
    buoyancy isa BuoyancyTracer && @test base(BuoyancyAnomalyCriterion(δb)) ≈ z_base
end

function test_potential_energy_mixed_layer_depth(grid, buoyancy; N² = 1e-3)
    new_tracers(grid) = buoyancy isa BuoyancyTracer ? (; b = CenterField(grid)) : (; T = CenterField(grid), S = CenterField(grid))
    C = new_tracers(grid)

    # Missing criterion arguments and parameters that aren't positive throw at construction
    @test_throws ArgumentError MixedLayerDepth(grid; criterion = PotentialEnergyCriterion())
    @test_throws ArgumentError PotentialEnergyCriterion(energy = 0)
    @test_throws ArgumentError PotentialEnergyCriterion(reference_density = -1)

    # A `BoussinesqEquationOfState` gives the criterion its reference density
    if buoyancy isa SeawaterBuoyancy && buoyancy.equation_of_state isa BoussinesqEquationOfState
        @test PotentialEnergyCriterion(buoyancy).reference_density == buoyancy.equation_of_state.reference_density
        ρᵣ = buoyancy.equation_of_state.reference_density
    else
        ρᵣ = PotentialEnergyCriterion().reference_density
    end

    # The z of the base of the mixed layer that `energy` defines, in the first column
    function base(C, energy; grid = grid)
        h = MixedLayerDepth(grid, buoyancy, C; criterion = PotentialEnergyCriterion(; energy, reference_density = ρᵣ))
        return cpu_interior(h)[1, 1, 1]
    end

    zᶠ = Array(znodes(grid, Face()))
    zₜ = zᶠ[end]

    # The base lies where ϕ, from its definition, reaches the energy. A uniform buoyancy doesn't
    # change ϕ, and removing the top cell's from `b` spares the definition the rounding error of
    # large values.
    set_stratification!(C, buoyancy; N²)
    b = column_buoyancy(buoyancy, C)
    b = b .- b[end]
    ϕ_column = ρᵣ * potential_energy_anomaly(b, zᶠ, zₜ - zᶠ[1])

    for fraction in (0.01, 0.3, 0.9)
        energy = fraction * ϕ_column
        @test isapprox(zₜ - base(C, energy), depth_from_definition(b, zᶠ, energy / ρᵣ), rtol = 1e-10)
    end

    # An energy that would mix the whole column finds no base
    @test base(C, 2ϕ_column) == -Inf

    # Over an immersed bottom 2 cells above the bottom of the grid, only the water above it mixes:
    # an energy between the ϕ of that water and of the whole column finds a base on the grid but
    # none above the bottom. `set!` fills the immersed cells too, so a kernel that mixed them would
    # find the same base on both.
    z_bottom = zᶠ[3]
    immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> z_bottom))
    C_immersed = new_tracers(immersed_grid)
    set_stratification!(C_immersed, buoyancy; N²)
    ϕ_water = ρᵣ * potential_energy_anomaly(b[3:end], zᶠ[3:end], zₜ - z_bottom)

    @test isapprox(zₜ - base(C_immersed, ϕ_water / 2; grid = immersed_grid),
                   depth_from_definition(b[3:end], zᶠ[3:end], ϕ_water / 2ρᵣ), rtol = 1e-10)

    energy = (ϕ_water + ϕ_column) / 2
    @test isfinite(base(C, energy))
    @test base(C_immersed, energy; grid = immersed_grid) == -Inf

    # A uniform column has no ϕ to reach. With TEOS-10, the density of cold water evaluated at the
    # depth of each cell, as the model's buoyancy does, would give this column a ϕ of about
    # 4.5e-5 J m⁻² over its 1 m.
    set_stratification!(C, buoyancy; N² = 0, T₀ = 2)
    @test base(C, 1e-6) == -Inf
end
#---

@testset "Tracer active diagnostics tests" begin
    @info "  Testing tracer diagnostics"
    for (grid_class, grid) in zip(keys(grids), values(grids))
        @info "    with $grid_class"
        for model_type in model_types
            @info "        with $model_type"
            for buoyancy in buoyancy_formulations
                @info "        with $(summary(buoyancy))"

                for coriolis in coriolis_formulations
                    @info "          with $(summary(coriolis))"
                    tracers = buoyancy isa BuoyancyTracer ? :b : (:S, :T, :b)
                    model = model_type(grid; buoyancy, tracers, coriolis)
                    buoyancy isa BuoyancyTracer ? set!(model, b = 9.87) : set!(model, S = 34.7, T = 0.5)

                    @info "            Testing buoyancy diagnostics"
                    test_buoyancy_diagnostics(model)
                end

                @info "            Testing mixed layer depth diagnostic"
                if !isnothing(buoyancy)
                    test_mixed_layer_depth(grid, buoyancy)
                    test_thresholds_below_a_mixed_layer(grid, buoyancy)
                    test_potential_energy_mixed_layer_depth(grid, buoyancy)
                else
                    @test_throws ErrorException test_mixed_layer_depth(grid, buoyancy)
                end
            end
        end
    end
end
