!> Preset builders for the cavity QLT spectra: the `pairs`, `equal`, `random` 8x2 mode-comb presets
!> (matching the legacy Fortran variants and `levisim.multiphysics.utils.shelf.FORTRAN_8x2`).
!> Physical coherent-scattering systems are built in Python (`MultiTrap`) and passed to the solver.
module levisim_cavity_presets
    use, intrinsic :: iso_c_binding, only: c_double
    use levisim_constants, only: dp, i64, pi, hbar, c_light, kB, kHz
    use levisim_cavity_spectra, only: cavity_system, allocate_cavity_system
    use levisim_rng, only: rng_state, rng_seed, rng_uniform
    implicit none
    private

    interface
        pure function c_expm1(val) bind(c, name="expm1")
            use, intrinsic :: iso_c_binding, only: c_double
            real(c_double), value :: val
            real(c_double) :: c_expm1
        end function c_expm1
    end interface

    public :: build_comb_preset

contains

    !> Build one of the 8x2 reference comb presets: 'pairs', 'equal', or 'random'.
    subroutine build_comb_preset(preset_name, sys, seed)
        character(len=*), intent(in)      :: preset_name
        type(cavity_system), intent(out)  :: sys
        integer(i64), intent(in), optional :: seed

        integer, parameter :: num_traps = 8, axes_per_trap = 2
        real(dp), parameter :: bead_radius = 75.0e-9_dp
        real(dp), parameter :: bead_density = 2200.0_dp
        real(dp), parameter :: gas_T = 300.0_dp
        real(dp), parameter :: gas_P_mbar = 1.0e-6_dp
        real(dp), parameter :: cav_L = 0.96e-2_dp
        real(dp), parameter :: cav_finesse = 40.0e3_dp

        real(dp) :: gamma_m, kappa, kBT_h, omega_gap, base_freq, jitter
        integer  :: trap, axis, d
        type(rng_state) :: rng
        integer(i64)    :: use_seed

        call allocate_cavity_system(sys, num_traps * axes_per_trap)

        ! Matches legacy CSCAVITY.h / shelf.FORTRAN_8x2 (Tania's gas damping formula)
        gamma_m = (1600.0_dp * gas_P_mbar / pi) / (500.0_dp * bead_density * bead_radius)
        kappa   = pi * c_light / (cav_finesse * cav_L)
        kBT_h   = kB * gas_T / hbar

        sys%delta         = -450.0_dp * kHz
        sys%kappa         = kappa
        sys%theta_hom     = 0.25_dp * pi
        sys%noise_photons = 0.0_dp
        sys%gamma_m       = gamma_m
        sys%g_light       = -40.0_dp * kHz
        sys%phase         = 0.0_dp
        sys%g_mech        = 0.0_dp

        select case (trim(preset_name))
        case ('pairs')
            base_freq = 312.0_dp * kHz
            omega_gap = 15.0_dp * kHz
            d = 0
            do trap = 1, num_traps
                do axis = 1, axes_per_trap
                    d = d + 1
                    sys%omega_m(d) = base_freq - real(trap - 1, dp) * omega_gap
                    if (axis == 2) sys%omega_m(d) = sys%omega_m(d) + omega_gap / 10.0_dp
                end do
            end do

        case ('equal')
            d = 0
            do trap = 1, num_traps
                do axis = 1, axes_per_trap
                    d = d + 1
                    sys%omega_m(d) = (320.0_dp - 3.0_dp * real(d - 1, dp)) * kHz
                end do
            end do
            ! Park modes (3, x) and (6, y) at 5 MHz as in ParametersEqual.f90
            sys%omega_m(5)  = 5000.0_dp * kHz
            sys%omega_m(12) = 5000.0_dp * kHz

        case ('random')
            use_seed = 42_i64
            if (present(seed)) use_seed = seed
            call rng_seed(rng, use_seed)
            d = 0
            do trap = 1, num_traps
                do axis = 1, axes_per_trap
                    d = d + 1
                    jitter = (2.0_dp * rng_uniform(rng) - 1.0_dp) * 2.5_dp * kHz
                    sys%omega_m(d) = (350.0_dp - 7.5_dp * real(d - 1, dp)) * kHz + jitter
                end do
            end do

        case default
            error stop "Unknown cavity preset (expected 'pairs', 'equal', or 'random')"
        end select

        do d = 1, sys%num_dims
            sys%n_bath(d) = 1.0_dp / real(c_expm1(real(sys%omega_m(d) / kBT_h, c_double)), dp)
        end do
    end subroutine build_comb_preset

end module levisim_cavity_presets
