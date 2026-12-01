!> Free-space optical tweezer Langevin dynamics and stochastic Runge-Kutta integrators.
!>
!> Matches `levisim.simulation.free_space.FreeSpaceSimulation` and
!> `levisim.simulation.integrators` (`KasdinRK4` / 'vector_4' and `Heun` / 'vector_2'):
!>
!>   dX = F(X) dt + G dW,   X = [x, y, z, px, py, pz]
!>
!> Supports both the full 3D elliptical Gaussian beam potential and harmonic frequency overrides,
!> gas + cold-feedback damping, optional photon-recoil radiation pressure, and arbitrary additive
!> noise channels (thermal + directed force).
module levisim_free_space
    use levisim_constants, only: dp, i64, kasdin_q, kasdin_a21, kasdin_a31, kasdin_a32, &
                                 kasdin_a41, kasdin_a42, kasdin_a43, kasdin_alpha
    use levisim_rng, only: rng_state, rng_seed, rng_normal
    implicit none
    private

    public :: free_space_params
    public :: free_space_drift
    public :: integrate_kasdin_rk4
    public :: integrate_kasdin_rk4_noise
    public :: integrate_heun
    public :: integrate_heun_noise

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

    !> Deterministic drift dX/dt for state X = [x, y, z, px, py, pz].
    pure subroutine free_space_drift(X, p, dXdt)
        real(dp), intent(in)                :: X(6)
        type(free_space_params), intent(in) :: p
        real(dp), intent(out)               :: dXdt(6)

        real(dp) :: x_pos, y_pos, z_pos, px, py, pz
        real(dp) :: inv_m, w, wx, wy, wz, ellipse, E_field, U_pot
        real(dp) :: Ftwx, Ftwy, Ftwz, phase_grad

        x_pos = X(1); y_pos = X(2); z_pos = X(3)
        px    = X(4); py    = X(5); pz    = X(6)
        inv_m = 1.0_dp / p%m

        if (p%override_omega) then
            Ftwx = -p%m * p%omega(1) * p%omega(1) * x_pos
            Ftwy = -p%m * p%omega(2) * p%omega(2) * y_pos
            Ftwz = -p%m * p%omega(3) * p%omega(3) * z_pos
        else
            w       = sqrt(1.0_dp + (z_pos / p%zR)**2)
            wx      = p%wx0 * w
            wy      = p%wy0 * w
            wz      = p%wz0 * w
            ellipse = (x_pos / wx)**2 + (y_pos / wy)**2
            E_field = (p%E0 / w) * exp(-ellipse)
            U_pot   = -0.5_dp * p%re_alpha * E_field * E_field
            Ftwx    = (2.0_dp * x_pos / (wx * wx)) * U_pot
            Ftwy    = (2.0_dp * y_pos / (wy * wy)) * U_pot
            Ftwz    = (2.0_dp * z_pos / (wz * wz)) * U_pot * (1.0_dp - 2.0_dp * ellipse)
        end if

        dXdt(1) = px * inv_m
        dXdt(2) = py * inv_m
        dXdt(3) = pz * inv_m
        dXdt(4) = Ftwx - p%gamma(1) * px
        dXdt(5) = Ftwy - p%gamma(2) * py
        dXdt(6) = Ftwz - p%gamma(3) * pz

        if (p%photon_recoil) then
            if (p%override_omega) then
                w       = sqrt(1.0_dp + (z_pos / p%zR)**2)
                ellipse = (x_pos / (p%wx0 * w))**2 + (y_pos / (p%wy0 * w))**2
                E_field = (p%E0 / w) * exp(-ellipse)
            end if
            phase_grad = p%k_wave - p%zR / (p%zR * p%zR + z_pos * z_pos)
            dXdt(6) = dXdt(6) + 0.5_dp * p%im_alpha * E_field * E_field * phase_grad
        end if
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

end module levisim_free_space
