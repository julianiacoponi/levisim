!> Standalone Fortran self-test suite for `levisim` Fortran modules (`make test`).
program test_fortran_core
    use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
    use levisim_constants, only: dp, i64, pi, kHz, us, deg_rad
    use levisim_rng, only: rng_state, rng_seed, rng_next_u64, rng_normal
    use levisim_free_space, only: free_space_params, integrate_kasdin_rk4, &
                                  integrate_heun, integrate_baoab
    use levisim_cavity_spectra, only: cavity_system, allocate_cavity_system, deallocate_cavity_system, &
                                      compute_lam_spectra, compute_hybridisation_spectra, &
                                      compute_drift_eigenvalues
    implicit none

    call test_rng_statistics()
    call test_rng_nonlinearity_and_vectors()
    call test_free_space_harmonic_conservation()
    call test_cavity_lam_vs_hybridisation()
    call test_cavity_stability_eigenvalues()

    write(output_unit, '(A)') 'ALL FORTRAN SELF-TESTS PASSED'

contains

    subroutine assert_true(cond, msg)
        logical, intent(in)          :: cond
        character(len=*), intent(in) :: msg
        if (.not. cond) then
            write(error_unit, '(A,A)') 'FAIL: ', trim(msg)
            stop 1
        end if
    end subroutine assert_true

    subroutine test_rng_statistics()
        type(rng_state) :: r1, r2
        integer, parameter :: N = 100000
        integer  :: i
        real(dp) :: z, mean_v, m2_v, var_v

        call rng_seed(r1, 12345_i64)
        call rng_seed(r2, 12345_i64)
        do i = 1, 10
            call assert_true(abs(rng_normal(r1) - rng_normal(r2)) <= 0.0_dp, 'RNG must be deterministic for same seed')
        end do

        call rng_seed(r1, 999_i64)
        mean_v = 0.0_dp
        m2_v   = 0.0_dp
        do i = 1, N
            z = rng_normal(r1)
            mean_v = mean_v + z
            m2_v   = m2_v + z * z
        end do
        mean_v = mean_v / real(N, dp)
        var_v  = m2_v / real(N, dp) - mean_v * mean_v

        call assert_true(abs(mean_v) < 0.02_dp, 'Gaussian RNG mean near 0')
        call assert_true(abs(var_v - 1.0_dp) < 0.03_dp, 'Gaussian RNG variance near 1')
        write(output_unit, '(A)') 'PASS: test_rng_statistics'
    end subroutine test_rng_statistics

    subroutine test_rng_nonlinearity_and_vectors()
        type(rng_state) :: r_ref, rA, rB, rAB
        integer(i64) :: w1, w2, w3, w4, a_val, b_val, ab_val
        integer :: i, nonlinear_count

        ! The seeded state is the start of the SplitMix64 stream, here the words of its reference C code
        call rng_seed(r_ref, 1477776061723855037_i64)
        call assert_true(r_ref%s(1) == int(z'1b8cfae92bc829e2', i64), 'SplitMix64 word 1 reference match')
        call assert_true(r_ref%s(2) == int(z'295883a20d7e72f3', i64), 'SplitMix64 word 2 reference match')
        call assert_true(r_ref%s(3) == int(z'bb823b1f6575a666', i64), 'SplitMix64 word 3 reference match')
        call assert_true(r_ref%s(4) == int(z'75cca1d6ff12fb6b', i64), 'SplitMix64 word 4 reference match')

        ! Exact Blackman & Vigna xoshiro256++ reference vector with 64-bit wraparound
        r_ref%s = [ &
            int(z'fffffffffffffff1', i64), &
            int(z'0fedcba987654321', i64), &
            int(z'5a5a5a5a5a5a5a5a', i64), &
            int(z'800000000000001f', i64) ]
        w1 = rng_next_u64(r_ref)
        w2 = rng_next_u64(r_ref)
        w3 = rng_next_u64(r_ref)
        w4 = rng_next_u64(r_ref)
        call assert_true(w1 == int(z'00000000083ffff1', i64), 'xoshiro256++ step 1 reference match')
        call assert_true(w2 == int(z'9a2b3c4d5626f9d2', i64), 'xoshiro256++ step 2 reference match')
        call assert_true(w3 == int(z'692b2276f2c5efce', i64), 'xoshiro256++ step 3 reference match')
        call assert_true(w4 == int(z'b21788336a399e93', i64), 'xoshiro256++ step 4 reference match')

        ! F2-nonlinearity test: f(A xor B) /= f(A) xor f(B)
        call rng_seed(rA, 101_i64)
        call rng_seed(rB, 202_i64)
        rAB%s = ieor(rA%s, rB%s)
        rAB%has_spare = .false.
        rAB%spare = 0.0_dp

        nonlinear_count = 0
        do i = 1, 100
            a_val  = rng_next_u64(rA)
            b_val  = rng_next_u64(rB)
            ab_val = rng_next_u64(rAB)
            if (ab_val /= ieor(a_val, b_val)) nonlinear_count = nonlinear_count + 1
        end do
        call assert_true(nonlinear_count == 100, 'xoshiro256++ scrambler must not be F2-linear')
        write(output_unit, '(A)') 'PASS: test_rng_nonlinearity_and_vectors'
    end subroutine test_rng_nonlinearity_and_vectors

    subroutine test_free_space_harmonic_conservation()
        type(free_space_params) :: p
        integer, parameter :: n_steps = 2000
        real(dp) :: X0(6), G(6, 3), S(3)
        real(dp), allocatable :: X_rk4(:,:), X_heun(:,:), X_baoab(:,:)
        real(dp) :: dt, E0, E_rk4, E_heun, E_baoab
        integer  :: info

        allocate(X_rk4(6, n_steps + 1), X_heun(6, n_steps + 1), X_baoab(6, n_steps + 1))

        p%m              = 1.0e-18_dp
        p%gamma          = 0.0_dp
        p%override_omega = .true.
        p%omega          = [100.0_dp * kHz, 120.0_dp * kHz, 30.0_dp * kHz]
        p%photon_recoil  = .false.

        X0 = [1.0e-8_dp, 0.5e-8_dp, 0.2e-8_dp, 0.0_dp, 0.0_dp, 0.0_dp]
        G  = 0.0_dp
        S  = 0.0_dp
        dt = 0.05_dp * us

        call integrate_kasdin_rk4(X0, p, 3, G, S, dt, n_steps, 1_i64, X_rk4)
        call integrate_heun(X0, p, 3, G, S, dt, n_steps, 1_i64, X_heun)
        call integrate_baoab(X0, p, 3, G, S, dt, n_steps, 1_i64, X_baoab, info)
        call assert_true(info == 0, 'BAOAB info')

        E0      = 0.5_dp * p%m * sum((p%omega**2) * (X0(1:3)**2))
        E_rk4   = 0.5_dp * p%m * sum((p%omega**2) * (X_rk4(1:3, n_steps + 1)**2)) &
                + 0.5_dp / p%m * sum(X_rk4(4:6, n_steps + 1)**2)
        E_heun  = 0.5_dp * p%m * sum((p%omega**2) * (X_heun(1:3, n_steps + 1)**2)) &
                + 0.5_dp / p%m * sum(X_heun(4:6, n_steps + 1)**2)
        E_baoab = 0.5_dp * p%m * sum((p%omega**2) * (X_baoab(1:3, n_steps + 1)**2)) &
                + 0.5_dp / p%m * sum(X_baoab(4:6, n_steps + 1)**2)

        call assert_true(abs(E_rk4 - E0) / E0 < 1.0e-3_dp, 'Kasdin RK4 conserves harmonic energy')
        call assert_true(abs(E_heun - E0) / E0 < 5.0e-2_dp, 'Heun conserves harmonic energy')
        call assert_true(abs(E_baoab - E0) / E0 < 1.0e-3_dp, 'Symplectic BAOAB conserves harmonic energy')
        call assert_true(abs(E_rk4 - E0) < abs(E_heun - E0), 'Kasdin RK4 is more accurate than Heun')
        deallocate(X_rk4, X_heun, X_baoab)
        write(output_unit, '(A)') 'PASS: test_free_space_harmonic_conservation'
    end subroutine test_free_space_harmonic_conservation

    !> Two traps (x1, y1, x2, y2) of the web cavity lab, Delta/2pi = -450 kHz, at the node
    !> (Phi = 0.5 pi) or off it (Phi = 0.35 pi), with the second tweezer's phase phi2. The arrays are
    !> levisim_fortran._extract_multitrap_arrays(_make_web_lab_cavity(phi2_deg, phi_sw_pi)) of
    !> tests/test_fortran_bindings.py: the systems are built by Python's MultiTrap, as in use.
    subroutine web_lab_pair(off_node, phi2_deg, sys)
        logical, intent(in)              :: off_node
        real(dp), intent(in)             :: phi2_deg
        type(cavity_system), intent(out) :: sys

        call allocate_cavity_system(sys, 4)
        sys%delta     = -2827433.3882308137_dp
        sys%kappa     = 2452671.3116000695_dp
        sys%theta_hom = 0.25_dp * pi
        sys%omega_m   = [982299.0997163221_dp, 853245.2897245625_dp, 955806.4887755525_dp, 864777.2993683569_dp]
        sys%gamma_m   = [0.0072580138590347485_dp, 0.0072580138590347485_dp, &
                         0.00724595735760778_dp, 0.00724595735760778_dp]
        sys%n_bath    = [42963834.47429563_dp, 47746784.12040526_dp, 44153743.63797103_dp, 47109548.36790955_dp]
        sys%phase     = [0.0_dp, 0.0_dp, phi2_deg * deg_rad, phi2_deg * deg_rad]
        if (off_node) then
            sys%g_light = [-124488.91017575038_dp, -133572.04904000173_dp, -126078.13927548901_dp, -132547.83471529736_dp]
            sys%g_mech(1, 2) = -5144.145422943561_dp
            sys%g_mech(2, 1) = -5144.145422943561_dp
            sys%g_mech(3, 4) = -5162.073020301974_dp
            sys%g_mech(4, 3) = -5162.073020301974_dp
        else
            sys%g_light = [-139717.17018475183_dp, -149911.41525217748_dp, -141500.80370100052_dp, -148761.9126426008_dp]
        end if
    end subroutine web_lab_pair

    subroutine test_cavity_lam_vs_hybridisation()
        type(cavity_system) :: sys
        integer, parameter :: n_omega = 64
        real(dp) :: omega_grid(n_omega)
        real(dp) :: S_hh_lam(n_omega), S_het_lam(n_omega), S_pos_lam(4, n_omega), S_xy_lam(n_omega)
        real(dp) :: S_hh_hyb(n_omega), S_het_hyb(n_omega), S_pos_hyb(4, n_omega), S_xy_hyb(n_omega)
        integer  :: k, info_lam, info_hyb
        real(dp) :: rel_hh, rel_het, rel_pos, rel_xy

        ! Non-trivial 2-trap (4D) system with non-zero phase (phi2 = 30 deg)
        ! and off-node standing-wave position (phi_sw = 0.35*pi => g_xy /= 0)
        call web_lab_pair(.true., 30.0_dp, sys)

        do k = 1, n_omega
            omega_grid(k) = (120.0_dp + 50.0_dp * real(k - 1, dp) / real(n_omega - 1, dp)) * kHz
        end do

        call compute_lam_spectra(sys, n_omega, omega_grid, S_hh_lam, S_het_lam, S_pos_lam, S_xy_lam, info_lam)
        call compute_hybridisation_spectra(sys, n_omega, omega_grid, S_hh_hyb, S_het_hyb, S_pos_hyb, S_xy_hyb, info_hyb)

        call assert_true(info_lam == 0 .and. info_hyb == 0, 'LAPACK solvers succeed')

        rel_hh  = maxval(abs(S_hh_lam  - S_hh_hyb)  / max(abs(S_hh_lam),  1.0e-30_dp))
        rel_het = maxval(abs(S_het_lam - S_het_hyb) / max(abs(S_het_lam), 1.0e-30_dp))
        rel_pos = maxval(abs(S_pos_lam - S_pos_hyb) / max(abs(S_pos_lam), 1.0e-30_dp))
        rel_xy  = maxval(abs(S_xy_lam  - S_xy_hyb)  / max(abs(S_xy_lam),  1.0e-30_dp))

        call assert_true(rel_hh  < 1.0e-11_dp, 'LAM vs Hybridisation S_hh agreement')
        call assert_true(rel_het < 1.0e-11_dp, 'LAM vs Hybridisation S_het agreement')
        call assert_true(rel_pos < 1.0e-11_dp, 'LAM vs Hybridisation S_pos agreement')
        call assert_true(rel_xy  < 1.0e-11_dp, 'LAM vs Hybridisation Re S_x1y1 agreement')

        call deallocate_cavity_system(sys)
        write(output_unit, '(A)') 'PASS: test_cavity_lam_vs_hybridisation'
    end subroutine test_cavity_lam_vs_hybridisation

    subroutine test_cavity_stability_eigenvalues()
        type(cavity_system) :: sys_stable, sys_unstable
        complex(dp) :: eigs(10)
        integer :: info

        ! phi2 = 30 deg is stable
        call web_lab_pair(.false., 30.0_dp, sys_stable)
        call compute_drift_eigenvalues(sys_stable, eigs, info)
        call assert_true(info == 0, 'ZGEEV succeeds for stable system')
        call assert_true(maxval(real(eigs, dp)) <= 1.0e-3_dp, 'phi2=30 deg must be linearly stable')

        ! phi2 = 90 deg is non-reciprocally unstable
        call web_lab_pair(.false., 90.0_dp, sys_unstable)
        call compute_drift_eigenvalues(sys_unstable, eigs, info)
        call assert_true(info == 0, 'ZGEEV succeeds for unstable system')
        call assert_true(maxval(real(eigs, dp)) > 1.0_dp, 'phi2=90 deg must be linearly unstable')

        call deallocate_cavity_system(sys_stable)
        call deallocate_cavity_system(sys_unstable)
        write(output_unit, '(A)') 'PASS: test_cavity_stability_eigenvalues'
    end subroutine test_cavity_stability_eigenvalues

end program test_fortran_core
