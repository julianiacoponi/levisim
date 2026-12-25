!> Free-space optical tweezer Langevin dynamics and stochastic integrators.
!>
!> Matches `levisim.simulation.free_space.FreeSpaceSimulation` and
!> `levisim.simulation.integrators` (`KasdinRK4` / 'vector_4', `Heun` / 'vector_2',
!> and symplectic `BAOAB` / 'baoab'):
!>
!>   dX = F(X) dt + G dW,   X = [x, y, z, px, py, pz]
!>
!> Supports both the full 3D elliptical Gaussian beam potential and harmonic frequency overrides,
!> gas + cold-feedback damping, optional photon-recoil radiation pressure, and arbitrary additive
!> noise channels (per-axis thermal force PSD Sth_j + directed force).
module levisim_free_space
    use levisim_constants, only: dp, i64, kasdin_q, kasdin_a21, kasdin_a31, kasdin_a32, &
                                 kasdin_a41, kasdin_a42, kasdin_a43, kasdin_alpha
    use levisim_rng, only: rng_state, rng_seed, rng_normal
    implicit none
    private

    public :: free_space_params
    public :: free_space_force
    public :: free_space_drift
    public :: compute_ou_coefficients
    public :: integrate_kasdin_rk4
    public :: integrate_kasdin_rk4_noise
    public :: integrate_heun
    public :: integrate_heun_noise
    public :: integrate_baoab
    public :: integrate_baoab_noise

    !> `info` of a BAOAB run whose growth or noise in one step overflows (LAPACK's own codes for a 3x3 matrix end at 15)
    integer, parameter, public :: info_overflow = 1000

    interface
        subroutine dsyevd(jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info)
            import :: dp
            character(len=1), intent(in) :: jobz, uplo
            integer, intent(in)          :: n, lda, lwork, liwork
            real(dp), intent(inout)      :: a(lda, *)
            real(dp), intent(out)        :: w(*), work(*)
            integer, intent(out)         :: iwork(*), info
        end subroutine dsyevd
    end interface

    type :: free_space_params
        real(dp) :: m              = 0.0_dp       !< Bead mass [kg]
        real(dp) :: gamma(3)       = 0.0_dp       !< Total damping (Gamma_x, Gamma_y, Gamma_z) [rad/s]
        logical  :: override_omega = .false.      !< Use harmonic omega instead of Gaussian tweezer
        real(dp) :: omega(3)       = 0.0_dp       !< Harmonic trap frequencies [rad/s]
        real(dp) :: E0             = 0.0_dp       !< Peak electric field amplitude [V/m]
        real(dp) :: zR             = 1.0_dp       !< Rayleigh range [m]
        real(dp) :: wx0            = 1.0_dp       !< Waist along x [m]
        real(dp) :: wy0            = 1.0_dp       !< Waist along y [m]
        real(dp) :: wz0            = 1.0_dp       !< Axial waist parameter sqrt(2)*zR [m]
        real(dp) :: re_alpha       = 0.0_dp       !< Real part of effective polarisability [C*m^2/V]
        real(dp) :: im_alpha       = 0.0_dp       !< Imag part of effective polarisability [C*m^2/V]
        real(dp) :: k_wave         = 0.0_dp       !< Optical wavenumber 2*pi/lambda [1/m]
        logical  :: photon_recoil  = .false.      !< Include axial radiation pressure force
    end type free_space_params

contains

    !> Position-dependent force F(q) = F_trap(q) + F_recoil(q) (excludes -gamma * p).
    pure subroutine free_space_force(q, p, F)
        real(dp), intent(in)                :: q(3)
        type(free_space_params), intent(in) :: p
        real(dp), intent(out)               :: F(3)

        real(dp) :: x_pos, y_pos, z_pos
        real(dp) :: w, wx, wy, wz, ellipse, E_field, U_pot, phase_grad

        x_pos = q(1); y_pos = q(2); z_pos = q(3)

        if (p%override_omega) then
            F(1) = -p%m * p%omega(1) * p%omega(1) * x_pos
            F(2) = -p%m * p%omega(2) * p%omega(2) * y_pos
            F(3) = -p%m * p%omega(3) * p%omega(3) * z_pos
        else
            w       = sqrt(1.0_dp + (z_pos / p%zR)**2)
            wx      = p%wx0 * w
            wy      = p%wy0 * w
            wz      = p%wz0 * w
            ellipse = (x_pos / wx)**2 + (y_pos / wy)**2
            E_field = (p%E0 / w) * exp(-ellipse)
            U_pot   = -0.5_dp * p%re_alpha * E_field * E_field
            F(1)    = (2.0_dp * x_pos / (wx * wx)) * U_pot
            F(2)    = (2.0_dp * y_pos / (wy * wy)) * U_pot
            F(3)    = (2.0_dp * z_pos / (wz * wz)) * U_pot * (1.0_dp - 2.0_dp * ellipse)
        end if

        if (p%photon_recoil) then
            if (p%override_omega) then
                w       = sqrt(1.0_dp + (z_pos / p%zR)**2)
                ellipse = (x_pos / (p%wx0 * w))**2 + (y_pos / (p%wy0 * w))**2
                E_field = (p%E0 / w) * exp(-ellipse)
            end if
            phase_grad = p%k_wave - p%zR / (p%zR * p%zR + z_pos * z_pos)
            F(3) = F(3) + 0.5_dp * p%im_alpha * E_field * E_field * phase_grad
        end if
    end subroutine free_space_force

    !> Deterministic drift dX/dt for state X = [x, y, z, px, py, pz].
    pure subroutine free_space_drift(X, p, dXdt)
        real(dp), intent(in)                :: X(6)
        type(free_space_params), intent(in) :: p
        real(dp), intent(out)               :: dXdt(6)

        real(dp) :: inv_m, F(3)

        inv_m = 1.0_dp / p%m
        call free_space_force(X(1:3), p, F)

        dXdt(1) = X(4) * inv_m
        dXdt(2) = X(5) * inv_m
        dXdt(3) = X(6) * inv_m
        dXdt(4) = F(1) - p%gamma(1) * X(4)
        dXdt(5) = F(2) - p%gamma(2) * X(5)
        dXdt(6) = F(3) - p%gamma(3) * X(6)
    end subroutine free_space_drift

    !> Kasdin 4-stage stochastic RK4 using pre-supplied standard normal variates.
    !> `normals` has Fortran shape (num_noises, 4, num_steps), which matches a C-contiguous
    !> NumPy array of shape (num_steps, 4, num_noises) with zero transpose.
    !> `X_out` has Fortran shape (6, num_steps + 1), matching C-order (num_steps + 1, 6).
    subroutine integrate_kasdin_rk4_noise(X0, p, num_noises, G, S, dt, num_steps, normals, X_out)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        real(dp), intent(in)                :: normals(num_noises, 4, num_steps)
        real(dp), intent(out)               :: X_out(6, num_steps + 1)

        real(dp) :: sigma(num_noises, 4)
        real(dp) :: Xn(6), Xs(6), f(6), g_vec(6)
        real(dp) :: K1(6), K2(6), K3(6), K4(6)
        real(dp) :: dw(num_noises)
        integer  :: n, i, j

        do i = 1, 4
            do j = 1, num_noises
                sigma(j, i) = sqrt(kasdin_q(i) * S(j) / dt)
            end do
        end do

        X_out(:, 1) = X0

        do n = 1, num_steps
            Xn = X_out(:, n)

            ! Stage 1
            call free_space_drift(Xn, p, f)
            dw = normals(:, 1, n) * sigma(:, 1)
            g_vec = matmul(G, dw)
            K1 = (f + g_vec) * dt

            ! Stage 2
            Xs = Xn + kasdin_a21 * K1
            call free_space_drift(Xs, p, f)
            dw = normals(:, 2, n) * sigma(:, 2)
            g_vec = matmul(G, dw)
            K2 = (f + g_vec) * dt

            ! Stage 3
            Xs = Xn + kasdin_a31 * K1 + kasdin_a32 * K2
            call free_space_drift(Xs, p, f)
            dw = normals(:, 3, n) * sigma(:, 3)
            g_vec = matmul(G, dw)
            K3 = (f + g_vec) * dt

            ! Stage 4
            Xs = Xn + kasdin_a41 * K1 + kasdin_a42 * K2 + kasdin_a43 * K3
            call free_space_drift(Xs, p, f)
            dw = normals(:, 4, n) * sigma(:, 4)
            g_vec = matmul(G, dw)
            K4 = (f + g_vec) * dt

            X_out(:, n + 1) = Xn + kasdin_alpha(1) * K1 + kasdin_alpha(2) * K2 &
                                 + kasdin_alpha(3) * K3 + kasdin_alpha(4) * K4
        end do
    end subroutine integrate_kasdin_rk4_noise

    !> Kasdin 4-stage stochastic RK4 generating Gaussian noise on-the-fly in Fortran.
    subroutine integrate_kasdin_rk4(X0, p, num_noises, G, S, dt, num_steps, seed, X_out)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        integer(i64), intent(in)            :: seed
        real(dp), intent(out)               :: X_out(6, num_steps + 1)

        type(rng_state) :: rng
        real(dp) :: sigma(num_noises, 4)
        real(dp) :: Xn(6), Xs(6), f(6), g_vec(6)
        real(dp) :: K1(6), K2(6), K3(6), K4(6)
        real(dp) :: dw(num_noises)
        integer  :: n, i, j

        call rng_seed(rng, seed)
        do i = 1, 4
            do j = 1, num_noises
                sigma(j, i) = sqrt(kasdin_q(i) * S(j) / dt)
            end do
        end do

        X_out(:, 1) = X0

        do n = 1, num_steps
            Xn = X_out(:, n)

            ! Stage 1
            call free_space_drift(Xn, p, f)
            do j = 1, num_noises
                dw(j) = rng_normal(rng) * sigma(j, 1)
            end do
            g_vec = matmul(G, dw)
            K1 = (f + g_vec) * dt

            ! Stage 2
            Xs = Xn + kasdin_a21 * K1
            call free_space_drift(Xs, p, f)
            do j = 1, num_noises
                dw(j) = rng_normal(rng) * sigma(j, 2)
            end do
            g_vec = matmul(G, dw)
            K2 = (f + g_vec) * dt

            ! Stage 3
            Xs = Xn + kasdin_a31 * K1 + kasdin_a32 * K2
            call free_space_drift(Xs, p, f)
            do j = 1, num_noises
                dw(j) = rng_normal(rng) * sigma(j, 3)
            end do
            g_vec = matmul(G, dw)
            K3 = (f + g_vec) * dt

            ! Stage 4
            Xs = Xn + kasdin_a41 * K1 + kasdin_a42 * K2 + kasdin_a43 * K3
            call free_space_drift(Xs, p, f)
            do j = 1, num_noises
                dw(j) = rng_normal(rng) * sigma(j, 4)
            end do
            g_vec = matmul(G, dw)
            K4 = (f + g_vec) * dt

            X_out(:, n + 1) = Xn + kasdin_alpha(1) * K1 + kasdin_alpha(2) * K2 &
                                 + kasdin_alpha(3) * K3 + kasdin_alpha(4) * K4
        end do
    end subroutine integrate_kasdin_rk4

    !> Improved Euler (Heun / 'vector_2') stochastic integrator with pre-supplied normals.
    !> `normals` has Fortran shape (num_noises, num_steps), matching C-order (num_steps, num_noises).
    subroutine integrate_heun_noise(X0, p, num_noises, G, S, dt, num_steps, normals, X_out)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        real(dp), intent(in)                :: normals(num_noises, num_steps)
        real(dp), intent(out)               :: X_out(6, num_steps + 1)

        real(dp) :: sigma(num_noises), dw(num_noises)
        real(dp) :: Xn(6), Xs(6), f(6), noise_inc(6), K1(6), K2(6)
        integer  :: n, j

        do j = 1, num_noises
            sigma(j) = sqrt(dt * S(j))
        end do

        X_out(:, 1) = X0

        do n = 1, num_steps
            Xn = X_out(:, n)
            dw = normals(:, n) * sigma
            noise_inc = matmul(G, dw)

            call free_space_drift(Xn, p, f)
            K1 = f * dt + noise_inc
            Xs = Xn + K1

            call free_space_drift(Xs, p, f)
            K2 = f * dt + noise_inc

            X_out(:, n + 1) = Xn + 0.5_dp * (K1 + K2)
        end do
    end subroutine integrate_heun_noise

    !> Improved Euler (Heun / 'vector_2') stochastic integrator generating noise on-the-fly.
    subroutine integrate_heun(X0, p, num_noises, G, S, dt, num_steps, seed, X_out)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        integer(i64), intent(in)            :: seed
        real(dp), intent(out)               :: X_out(6, num_steps + 1)

        type(rng_state) :: rng
        real(dp) :: sigma(num_noises), dw(num_noises)
        real(dp) :: Xn(6), Xs(6), f(6), noise_inc(6), K1(6), K2(6)
        integer  :: n, j

        call rng_seed(rng, seed)
        do j = 1, num_noises
            sigma(j) = sqrt(dt * S(j))
        end do

        X_out(:, 1) = X0

        do n = 1, num_steps
            Xn = X_out(:, n)
            do j = 1, num_noises
                dw(j) = rng_normal(rng) * sigma(j)
            end do
            noise_inc = matmul(G, dw)

            call free_space_drift(Xn, p, f)
            K1 = f * dt + noise_inc
            Xs = Xn + K1

            call free_space_drift(Xs, p, f)
            K2 = f * dt + noise_inc

            X_out(:, n + 1) = Xn + 0.5_dp * (K1 + K2)
        end do
    end subroutine integrate_heun

    !> Exact Ornstein-Uhlenbeck step coefficients (c_ou, L_ou) for
    !>   dp = -diag(gamma) * p dt + G_p dW,  Var(dW_k) = S_k dt
    !> L_ou is the symmetric root of the covariance of one step, which unlike V*sqrt(w) does not depend on the signs that
    !> LAPACK gives the eigenvectors V.
    !> Matches `levisim.simulation.integrators._ou_coefficients`.
    !> `info` is 0, `info_overflow` if a coefficient is not finite (the growth of an anti-damped axis; LAPACK may return NaN
    !> from such a covariance with INFO = 0), or the INFO of LAPACK DSYEVD if it cannot diagonalise the noise covariance.
    subroutine compute_ou_coefficients(gamma, num_noises, G_p, S, dt, c_ou, L_ou, info)
        use, intrinsic :: iso_c_binding, only: c_double
        real(dp), intent(in)  :: gamma(3)
        integer, intent(in)   :: num_noises
        real(dp), intent(in)  :: G_p(3, num_noises)
        real(dp), intent(in)  :: S(num_noises)
        real(dp), intent(in)  :: dt
        real(dp), intent(out) :: c_ou(3)
        real(dp), intent(out) :: L_ou(3, 3)
        integer, intent(out)  :: info

        integer, parameter :: lwork = 64, liwork = 32
        real(dp) :: D(3, 3), sigma_ou(3, 3), eigvecs(3, 3), eigvals(3), scaled(3, 3), work(lwork)
        integer  :: iwork(liwork)
        real(dp) :: gsum, x, phi_val, max_diag, off_diag
        integer  :: i, j, k

        interface
            pure function c_expm1(val) bind(c, name="expm1")
                use, intrinsic :: iso_c_binding, only: c_double
                real(c_double), value :: val
                real(c_double) :: c_expm1
            end function c_expm1
        end interface

        c_ou = exp(-gamma * dt)
        L_ou = 0.0_dp
        info = 0

        if (.not. all(c_ou <= huge(1.0_dp))) then      ! (true for NaN as well)
            info = info_overflow
            return
        end if
        if (num_noises <= 0) return
        if (all(S <= 0.0_dp)) return

        D = 0.0_dp
        do k = 1, num_noises
            do j = 1, 3
                do i = 1, 3
                    D(i, j) = D(i, j) + G_p(i, k) * S(k) * G_p(j, k)
                end do
            end do
        end do

        do j = 1, 3
            do i = 1, 3
                gsum = gamma(i) + gamma(j)
                x    = gsum * dt
                if (abs(x) > 1.0e-8_dp) then
                    phi_val = -real(c_expm1(-real(x, c_double)), dp) / gsum
                else
                    phi_val = dt * (1.0_dp - 0.5_dp * x + (x * x) / 6.0_dp - (x * x * x) / 24.0_dp)
                end if
                sigma_ou(i, j) = D(i, j) * phi_val
            end do
        end do
        sigma_ou = 0.5_dp * (sigma_ou + transpose(sigma_ou))
        if (.not. all(abs(sigma_ou) <= huge(1.0_dp))) then
            info = info_overflow
            return
        end if

        ! relative test (sigma_ou is ~1e-45 in SI units, so no absolute floor)
        max_diag = max(abs(sigma_ou(1, 1)), max(abs(sigma_ou(2, 2)), abs(sigma_ou(3, 3))))
        off_diag = max(abs(sigma_ou(1, 2)), max(abs(sigma_ou(1, 3)), abs(sigma_ou(2, 3))))
        if (off_diag <= 1.0e-12_dp * max_diag) then
            do i = 1, 3
                L_ou(i, i) = sqrt(max(0.0_dp, sigma_ou(i, i)))
            end do
            return
        end if

        eigvecs = sigma_ou
        call dsyevd('V', 'L', 3, eigvecs, 3, eigvals, work, lwork, iwork, liwork, info)
        if (info /= 0) return
        do j = 1, 3
            scaled(:, j) = eigvecs(:, j) * sqrt(max(0.0_dp, eigvals(j)))
        end do
        L_ou = matmul(scaled, transpose(eigvecs))
    end subroutine compute_ou_coefficients

    !> Symplectic BAOAB Langevin splitting integrator (Leimkuhler & Matthews 2013)
    !> using pre-supplied standard normal variates.
    !> `normals` has Fortran shape (3, num_steps), matching C-order (num_steps, 3).
    !> `info` is that of `compute_ou_coefficients`; `X_out` holds only X0 if it is not 0.
    subroutine integrate_baoab_noise(X0, p, num_noises, G, S, dt, num_steps, normals, X_out, info)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        real(dp), intent(in)                :: normals(3, num_steps)
        real(dp), intent(out)               :: X_out(6, num_steps + 1)
        integer, intent(out)                :: info

        real(dp) :: c_ou(3), L_ou(3, 3), F(3), q(3), pm(3), mom_noise(3)
        real(dp) :: G_p(3, num_noises), half_dt, inv_m
        integer  :: n

        X_out(:, 1) = X0
        info = 0
        if (num_steps <= 0) return

        G_p = G(4:6, :)
        call compute_ou_coefficients(p%gamma, num_noises, G_p, S, dt, c_ou, L_ou, info)
        if (info /= 0) return
        half_dt = 0.5_dp * dt
        inv_m   = 1.0_dp / p%m

        call free_space_force(X0(1:3), p, F)

        do n = 1, num_steps
            q  = X_out(1:3, n)
            pm = X_out(4:6, n)

            ! B (half kick)
            pm = pm + half_dt * F
            ! A (half drift)
            q  = q + (half_dt * inv_m) * pm
            ! O (exact Ornstein-Uhlenbeck momentum update)
            mom_noise = matmul(L_ou, normals(:, n))
            pm = c_ou * pm + mom_noise
            ! A (half drift)
            q  = q + (half_dt * inv_m) * pm
            ! B (half kick at q_next)
            call free_space_force(q, p, F)
            pm = pm + half_dt * F

            X_out(1:3, n + 1) = q
            X_out(4:6, n + 1) = pm
        end do
    end subroutine integrate_baoab_noise

    !> Symplectic BAOAB Langevin splitting integrator generating noise on-the-fly.
    !> `info` is that of `compute_ou_coefficients`; `X_out` holds only X0 if it is not 0.
    subroutine integrate_baoab(X0, p, num_noises, G, S, dt, num_steps, seed, X_out, info)
        real(dp), intent(in)                :: X0(6)
        type(free_space_params), intent(in) :: p
        integer, intent(in)                 :: num_noises
        real(dp), intent(in)                :: G(6, num_noises)
        real(dp), intent(in)                :: S(num_noises)
        real(dp), intent(in)                :: dt
        integer, intent(in)                 :: num_steps
        integer(i64), intent(in)            :: seed
        real(dp), intent(out)               :: X_out(6, num_steps + 1)
        integer, intent(out)                :: info

        type(rng_state) :: rng
        real(dp) :: c_ou(3), L_ou(3, 3), F(3), q(3), pm(3), z(3), mom_noise(3)
        real(dp) :: G_p(3, num_noises), half_dt, inv_m
        integer  :: n, j

        X_out(:, 1) = X0
        info = 0
        if (num_steps <= 0) return

        call rng_seed(rng, seed)
        G_p = G(4:6, :)
        call compute_ou_coefficients(p%gamma, num_noises, G_p, S, dt, c_ou, L_ou, info)
        if (info /= 0) return
        half_dt = 0.5_dp * dt
        inv_m   = 1.0_dp / p%m

        call free_space_force(X0(1:3), p, F)

        do n = 1, num_steps
            q  = X_out(1:3, n)
            pm = X_out(4:6, n)

            do j = 1, 3
                z(j) = rng_normal(rng)
            end do

            ! B (half kick)
            pm = pm + half_dt * F
            ! A (half drift)
            q  = q + (half_dt * inv_m) * pm
            ! O (exact Ornstein-Uhlenbeck momentum update)
            mom_noise = matmul(L_ou, z)
            pm = c_ou * pm + mom_noise
            ! A (half drift)
            q  = q + (half_dt * inv_m) * pm
            ! B (half kick at q_next)
            call free_space_force(q, p, F)
            pm = pm + half_dt * F

            X_out(1:3, n + 1) = q
            X_out(4:6, n + 1) = pm
        end do
    end subroutine integrate_baoab

end module levisim_free_space
