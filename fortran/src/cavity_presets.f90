!> Preset builders for the cavity QLT spectra:
!>   - `pairs`, `equal`, `random` 8x2 mode-comb presets (matching the legacy Fortran variants
!>     and `levisim.multiphysics.utils.shelf.FORTRAN_8x2`)
!>   - `physical` coherent-scattering multi-trap builder matching the web cavity lab.
module levisim_cavity_presets
    use levisim_constants, only: dp, i64, pi, hbar, c_light, kB, eps0, m_air, &
                                 Hz, kHz, deg_rad, cm, um, nm, mW, mbar, c_zero
    use levisim_cavity_spectra, only: cavity_system, allocate_cavity_system
    use levisim_rng, only: rng_state, rng_seed, rng_uniform
    implicit none
    private

    public :: build_comb_preset
    public :: build_physical_cavity_system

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
            sys%n_bath(d) = kBT_h / sys%omega_m(d)
        end do
    end subroutine build_comb_preset

    !> Build a physical coherent-scattering multi-trap cavity system matching
    !> `levisim/web/server.py:compute_cavity_spectra` (`mode='physical'`).
    subroutine build_physical_cavity_system( &
        num_traps, delta_kHz, finesse, L_cm, waist_um, theta_hom_deg, &
        theta_tw_deg, phi_sw_pi, phi2_deg, power_mW, wavelength_nm, &
        radius_nm, pressure_mbar, temperature_K, photon_recoil, sys)

        integer, intent(in)              :: num_traps
        real(dp), intent(in)             :: delta_kHz, finesse, L_cm, waist_um
        real(dp), intent(in)             :: theta_hom_deg, theta_tw_deg, phi_sw_pi, phi2_deg
        real(dp), intent(in)             :: power_mW, wavelength_nm, radius_nm
        real(dp), intent(in)             :: pressure_mbar, temperature_K
        logical, intent(in)              :: photon_recoil
        type(cavity_system), intent(out) :: sys

        real(dp), parameter :: builtin_wx(8) = [0.9276_dp, 0.950_dp, 0.975_dp, 0.965_dp, &
                                                0.940_dp,  0.930_dp, 0.915_dp, 0.925_dp]
        real(dp), parameter :: builtin_wy(8) = [1.0679_dp, 1.050_dp, 1.025_dp, 1.015_dp, &
                                                1.020_dp,  1.010_dp, 1.055_dp, 1.045_dp]
        real(dp), parameter :: builtin_phi(8) = [0.0_dp, 30.0_dp, 20.0_dp, 30.0_dp, &
                                                 40.0_dp, 50.0_dp, 60.0_dp, 70.0_dp]
        real(dp), parameter :: rho_silica = 1850.0_dp
        real(dp), parameter :: epsr_silica = 1.98_dp

        integer     :: t, m, ix, iy
        real(dp)    :: Delta, L_m, w_cav, kappa, lambda_m, k_tw, omega_tw, omega_cav, V_cav, E0_cav
        real(dp)    :: theta_tw, Phi_sw, P_W, P_gas, T_gas, vth_gas
        real(dp)    :: r_m, V_b, m_b, alpha0, rad_corr, alpha_re, alpha_abs
        real(dp)    :: wx0, wy0, E0_tw, Ox, Oy, G_th, E_d, w_d(num_traps), drive_arr(num_traps)
        real(dp)    :: Ox_arr(num_traps), Oy_arr(num_traps), m_arr(num_traps)
        real(dp)    :: Gth_arr(num_traps), alpha_abs_arr(num_traps), E0_arr(num_traps)
        real(dp)    :: phi_arr(num_traps)
        real(dp)    :: denom, dphi, re_d, im_d, alpha_Rn, A0n, xzpf, yzpf, wd_sin, gx, gy, gxy
        real(dp)    :: rec_pref, Grec_x, Grec_y, nx, ny
        complex(dp) :: drive_n

        call allocate_cavity_system(sys, 2 * num_traps)

        Delta     = delta_kHz * kHz
        L_m       = L_cm * cm
        w_cav     = waist_um * um
        kappa     = pi * c_light / (finesse * L_m)
        lambda_m  = wavelength_nm * nm
        k_tw      = 2.0_dp * pi / lambda_m
        omega_tw  = c_light * k_tw
        omega_cav = omega_tw - Delta
        V_cav     = 0.25_dp * pi * w_cav * w_cav * L_m
        E0_cav    = sqrt(hbar * omega_cav / (2.0_dp * eps0 * V_cav))

        theta_tw  = theta_tw_deg * deg_rad
        Phi_sw    = phi_sw_pi * pi
        P_W       = power_mW * mW
        P_gas     = pressure_mbar * mbar
        T_gas     = temperature_K
        if (T_gas > 0.0_dp) then
            vth_gas = sqrt(8.0_dp * kB * T_gas / (pi * m_air))
        else
            vth_gas = 0.0_dp
        end if

        sys%delta         = Delta
        sys%kappa         = kappa
        sys%theta_hom     = theta_hom_deg * deg_rad
        sys%noise_photons = 0.0_dp

        do t = 1, num_traps
            wx0 = builtin_wx(mod(t - 1, 8) + 1) * um
            wy0 = builtin_wy(mod(t - 1, 8) + 1) * um
            E0_tw = sqrt(4.0_dp * P_W / (pi * c_light * eps0 * wx0 * wy0))

            r_m       = (radius_nm + 0.1_dp * real(t - 1, dp)) * nm
            V_b       = (4.0_dp / 3.0_dp) * pi * r_m**3
            m_b       = rho_silica * V_b
            alpha0    = 3.0_dp * V_b * eps0 * (epsr_silica - 1.0_dp) / (epsr_silica + 2.0_dp)
            rad_corr  = (k_tw**3 / (6.0_dp * pi * eps0)) * alpha0
            alpha_re  = alpha0 / (1.0_dp + rad_corr * rad_corr)
            alpha_abs = alpha0 / sqrt(1.0_dp + rad_corr * rad_corr)

            Ox = sqrt(alpha_re * E0_tw * E0_tw / (wx0 * wx0 * m_b))
            Oy = sqrt(alpha_re * E0_tw * E0_tw / (wy0 * wy0 * m_b))
            if (P_gas > 0.0_dp .and. T_gas > 0.0_dp) then
                G_th = (1.0_dp + pi / 8.0_dp) * (1.0_dp / (rho_silica * r_m)) &
                     * (m_air * vth_gas * P_gas / (kB * T_gas))
            else
                G_th = 0.0_dp
            end if

            E_d          = 0.5_dp * alpha0 * E0_tw * E0_cav
            w_d(t)       = E_d / hbar
            drive_arr(t) = w_d(t) * sin(theta_tw) * cos(Phi_sw)

            Ox_arr(t)        = Ox
            Oy_arr(t)        = Oy
            m_arr(t)         = m_b
            Gth_arr(t)       = G_th
            alpha_abs_arr(t) = alpha_abs
            E0_arr(t)        = E0_tw
            if (t == 1) then
                phi_arr(t) = 0.0_dp
            else if (t == 2) then
                phi_arr(t) = phi2_deg * deg_rad
            else
                phi_arr(t) = builtin_phi(mod(t - 1, 8) + 1) * deg_rad
            end if
        end do

        denom = Delta * Delta + 0.25_dp * kappa * kappa

        do t = 1, num_traps
            ix = 2 * t - 1
            iy = 2 * t

            ! Per-trap bead-frame static cavity field (static_cavity_phases=True):
            !   alpha_n = sum_m drive_m * exp(i * (phi_m - phi_n)) * (-Delta + i*kappa/2) / (Delta^2 + (kappa/2)^2)
            drive_n = c_zero
            do m = 1, num_traps
                dphi = phi_arr(m) - phi_arr(t)
                drive_n = drive_n + drive_arr(m) * cmplx(cos(dphi), sin(dphi), kind=dp)
            end do
            re_d     = real(drive_n, dp) / denom
            im_d     = aimag(drive_n) / denom
            alpha_Rn = re_d * (-Delta) - im_d * (0.5_dp * kappa)
            A0n      = 2.0_dp * alpha_Rn

            xzpf   = sqrt(hbar / (2.0_dp * m_arr(t) * Ox_arr(t)))
            yzpf   = sqrt(hbar / (2.0_dp * m_arr(t) * Oy_arr(t)))
            wd_sin = w_d(t) * sin(theta_tw)

            gx  = -wd_sin * k_tw * xzpf * sin(Phi_sw) * sin(theta_tw)
            gy  = -wd_sin * k_tw * yzpf * sin(Phi_sw) * cos(theta_tw)
            gxy = -A0n * wd_sin * (k_tw * xzpf) * (k_tw * yzpf) * sin(theta_tw) * cos(theta_tw) * cos(Phi_sw)

            nx = 1.0_dp / (exp(hbar * Ox_arr(t) / (kB * T_gas)) - 1.0_dp)
            ny = 1.0_dp / (exp(hbar * Oy_arr(t) / (kB * T_gas)) - 1.0_dp)
            if (photon_recoil .and. Gth_arr(t) > 0.0_dp) then
                rec_pref = (pi / (15.0_dp * hbar * eps0)) * ((alpha_abs_arr(t) * E0_arr(t)) / (2.0_dp * pi))**2 * (k_tw**5)
                Grec_x   = rec_pref * 2.0_dp * hbar / (2.0_dp * m_arr(t) * Ox_arr(t))
                Grec_y   = rec_pref * 1.0_dp * hbar / (2.0_dp * m_arr(t) * Oy_arr(t))
                nx = nx + Grec_x / Gth_arr(t)
                ny = ny + Grec_y / Gth_arr(t)
            end if

            sys%omega_m(ix) = Ox_arr(t)
            sys%omega_m(iy) = Oy_arr(t)
            sys%gamma_m(ix) = Gth_arr(t)
            sys%gamma_m(iy) = Gth_arr(t)
            sys%g_light(ix) = gx
            sys%g_light(iy) = gy
            sys%phase(ix)   = phi_arr(t)
            sys%phase(iy)   = phi_arr(t)
            sys%n_bath(ix)  = nx
            sys%n_bath(iy)  = ny
            sys%g_mech(ix, iy) = gxy
            sys%g_mech(iy, ix) = gxy
        end do
    end subroutine build_physical_cavity_system

end module levisim_cavity_presets
