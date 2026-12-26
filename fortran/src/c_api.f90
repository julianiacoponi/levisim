!> ISO_C_BINDING C ABI exposing `levisim` Fortran kernels to Python (`ctypes`) and C callers.
!>
!> Array layout convention:
!>   All 2D/3D arrays passed from C/NumPy (row-major) are declared with reversed dimensions
!>   in Fortran (column-major) so that contiguous NumPy arrays are passed with zero copies.
module levisim_c_api
    use, intrinsic :: iso_c_binding, only: c_double, c_int, c_int64_t
    use levisim_constants, only: dp, i64
    use levisim_free_space, only: free_space_params, integrate_kasdin_rk4, &
                                  integrate_kasdin_rk4_noise, integrate_heun, &
                                  integrate_heun_noise, integrate_baoab, &
                                  integrate_baoab_noise
    use levisim_cavity_spectra, only: cavity_system, allocate_cavity_system, &
                                      deallocate_cavity_system, compute_lam_spectra, &
                                      compute_hybridisation_spectra, compute_drift_eigenvalues
    implicit none
    private

    public :: levisim_free_space_rk4
    public :: levisim_free_space_rk4_noise
    public :: levisim_free_space_heun
    public :: levisim_free_space_heun_noise
    public :: levisim_free_space_baoab
    public :: levisim_free_space_baoab_noise
    public :: levisim_cavity_lam_spectra
    public :: levisim_cavity_hybrid_spectra
    public :: levisim_cavity_drift_eigenvalues

contains

    pure function unpack_free_space_params(p_vec) result(p)
        ! Layout of p_vec(17):
        !   1: m, 2..4: gamma(1:3), 5: override_omega (0/1), 6..8: omega(1:3),
        !   9: E0, 10: zR, 11: wx0, 12: wy0, 13: wz0,
        !   14: re_alpha, 15: im_alpha, 16: k_wave, 17: photon_recoil (0/1)
        real(c_double), intent(in) :: p_vec(17)
        type(free_space_params)    :: p

        p%m              = p_vec(1)
        p%gamma(1:3)     = p_vec(2:4)
        p%override_omega = (abs(p_vec(5)) > 0.5_dp)
        p%omega(1:3)     = p_vec(6:8)
        p%E0             = p_vec(9)
        p%zR             = p_vec(10)
        p%wx0            = p_vec(11)
        p%wy0            = p_vec(12)
        p%wz0            = p_vec(13)
        p%re_alpha       = p_vec(14)
        p%im_alpha       = p_vec(15)
        p%k_wave         = p_vec(16)
        p%photon_recoil  = (abs(p_vec(17)) > 0.5_dp)
    end function unpack_free_space_params

    subroutine levisim_free_space_rk4(X0, p_vec, num_noises, G_c, S, dt, num_steps, seed, X_out) &
        bind(C, name="levisim_free_space_rk4")
        real(c_double), intent(in)     :: X0(6)
        real(c_double), intent(in)     :: p_vec(17)
        integer(c_int), value          :: num_noises
        real(c_double), intent(in)     :: G_c(num_noises, 6)   !< C-order (6, num_noises)
        real(c_double), intent(in)     :: S(num_noises)
        real(c_double), value          :: dt
        integer(c_int), value          :: num_steps
        integer(c_int64_t), value      :: seed
        real(c_double), intent(out)    :: X_out(6, num_steps + 1)

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_kasdin_rk4(X0, p, num_noises, G_f, S, dt, num_steps, int(seed, i64), X_out)
    end subroutine levisim_free_space_rk4

    subroutine levisim_free_space_rk4_noise(X0, p_vec, num_noises, G_c, S, dt, num_steps, normals, X_out) &
        bind(C, name="levisim_free_space_rk4_noise")
        real(c_double), intent(in)  :: X0(6)
        real(c_double), intent(in)  :: p_vec(17)
        integer(c_int), value       :: num_noises
        real(c_double), intent(in)  :: G_c(num_noises, 6)
        real(c_double), intent(in)  :: S(num_noises)
        real(c_double), value       :: dt
        integer(c_int), value       :: num_steps
        real(c_double), intent(in)  :: normals(num_noises, 4, num_steps)
        real(c_double), intent(out) :: X_out(6, num_steps + 1)

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_kasdin_rk4_noise(X0, p, num_noises, G_f, S, dt, num_steps, normals, X_out)
    end subroutine levisim_free_space_rk4_noise

    subroutine levisim_free_space_heun(X0, p_vec, num_noises, G_c, S, dt, num_steps, seed, X_out) &
        bind(C, name="levisim_free_space_heun")
        real(c_double), intent(in)     :: X0(6)
        real(c_double), intent(in)     :: p_vec(17)
        integer(c_int), value          :: num_noises
        real(c_double), intent(in)     :: G_c(num_noises, 6)
        real(c_double), intent(in)     :: S(num_noises)
        real(c_double), value          :: dt
        integer(c_int), value          :: num_steps
        integer(c_int64_t), value      :: seed
        real(c_double), intent(out)    :: X_out(6, num_steps + 1)

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_heun(X0, p, num_noises, G_f, S, dt, num_steps, int(seed, i64), X_out)
    end subroutine levisim_free_space_heun

    subroutine levisim_free_space_heun_noise(X0, p_vec, num_noises, G_c, S, dt, num_steps, normals, X_out) &
        bind(C, name="levisim_free_space_heun_noise")
        real(c_double), intent(in)  :: X0(6)
        real(c_double), intent(in)  :: p_vec(17)
        integer(c_int), value       :: num_noises
        real(c_double), intent(in)  :: G_c(num_noises, 6)
        real(c_double), intent(in)  :: S(num_noises)
        real(c_double), value       :: dt
        integer(c_int), value       :: num_steps
        real(c_double), intent(in)  :: normals(num_noises, num_steps)
        real(c_double), intent(out) :: X_out(6, num_steps + 1)

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_heun_noise(X0, p, num_noises, G_f, S, dt, num_steps, normals, X_out)
    end subroutine levisim_free_space_heun_noise

    subroutine levisim_free_space_baoab(X0, p_vec, num_noises, G_c, S, dt, num_steps, seed, X_out, info) &
        bind(C, name="levisim_free_space_baoab")
        real(c_double), intent(in)     :: X0(6)
        real(c_double), intent(in)     :: p_vec(17)
        integer(c_int), value          :: num_noises
        real(c_double), intent(in)     :: G_c(num_noises, 6)
        real(c_double), intent(in)     :: S(num_noises)
        real(c_double), value          :: dt
        integer(c_int), value          :: num_steps
        integer(c_int64_t), value      :: seed
        real(c_double), intent(out)    :: X_out(6, num_steps + 1)
        integer(c_int), intent(out)    :: info   !< that of `compute_ou_coefficients`

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)
        integer  :: lapack_info

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_baoab(X0, p, num_noises, G_f, S, dt, num_steps, int(seed, i64), X_out, lapack_info)
        info = int(lapack_info, c_int)
    end subroutine levisim_free_space_baoab

    subroutine levisim_free_space_baoab_noise(X0, p_vec, num_noises, G_c, S, dt, num_steps, normals, X_out, info) &
        bind(C, name="levisim_free_space_baoab_noise")
        real(c_double), intent(in)  :: X0(6)
        real(c_double), intent(in)  :: p_vec(17)
        integer(c_int), value       :: num_noises
        real(c_double), intent(in)  :: G_c(num_noises, 6)
        real(c_double), intent(in)  :: S(num_noises)
        real(c_double), value       :: dt
        integer(c_int), value       :: num_steps
        real(c_double), intent(in)  :: normals(3, num_steps)
        real(c_double), intent(out) :: X_out(6, num_steps + 1)
        integer(c_int), intent(out) :: info   !< that of `compute_ou_coefficients`

        type(free_space_params) :: p
        real(dp) :: G_f(6, num_noises)
        integer  :: lapack_info

        p   = unpack_free_space_params(p_vec)
        G_f = transpose(G_c)
        call integrate_baoab_noise(X0, p, num_noises, G_f, S, dt, num_steps, normals, X_out, lapack_info)
        info = int(lapack_info, c_int)
    end subroutine levisim_free_space_baoab_noise

    subroutine pack_cavity_system(num_dims, delta, kappa, theta_hom, noise_photons, &
                                  omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, sys)
        integer(c_int), intent(in)       :: num_dims
        real(c_double), intent(in)       :: delta, kappa, theta_hom, noise_photons
        real(c_double), intent(in)       :: omega_m(num_dims), gamma_m(num_dims)
        real(c_double), intent(in)       :: g_light(num_dims), phase(num_dims), n_bath(num_dims)
        real(c_double), intent(in)       :: g_mech_c(num_dims, num_dims)
        type(cavity_system), intent(out) :: sys

        call allocate_cavity_system(sys, num_dims)
        sys%delta         = delta
        sys%kappa         = kappa
        sys%theta_hom     = theta_hom
        sys%noise_photons = noise_photons
        sys%omega_m       = omega_m
        sys%gamma_m       = gamma_m
        sys%g_light       = g_light
        sys%phase         = phase
        sys%n_bath        = n_bath
        sys%g_mech        = transpose(g_mech_c)
    end subroutine pack_cavity_system

    subroutine levisim_cavity_lam_spectra( &
        num_dims, delta, kappa, theta_hom, noise_photons, &
        omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, &
        n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, info) &
        bind(C, name="levisim_cavity_lam_spectra")

        integer(c_int), value       :: num_dims, n_omega
        real(c_double), value       :: delta, kappa, theta_hom, noise_photons
        real(c_double), intent(in)  :: omega_m(num_dims), gamma_m(num_dims)
        real(c_double), intent(in)  :: g_light(num_dims), phase(num_dims), n_bath(num_dims)
        real(c_double), intent(in)  :: g_mech_c(num_dims, num_dims)
        real(c_double), intent(in)  :: omega_grid(n_omega)
        real(c_double), intent(out) :: S_hh(n_omega), S_het(n_omega)
        real(c_double), intent(out) :: S_pos(num_dims, n_omega)
        real(c_double), intent(out) :: S_x1y1_re(n_omega)
        integer(c_int), intent(out) :: info

        type(cavity_system) :: sys
        integer :: lapack_info

        call pack_cavity_system(num_dims, delta, kappa, theta_hom, noise_photons, &
                                omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, sys)
        call compute_lam_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, lapack_info)
        info = int(lapack_info, c_int)
        call deallocate_cavity_system(sys)
    end subroutine levisim_cavity_lam_spectra

    subroutine levisim_cavity_hybrid_spectra( &
        num_dims, delta, kappa, theta_hom, noise_photons, &
        omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, &
        n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, info) &
        bind(C, name="levisim_cavity_hybrid_spectra")

        integer(c_int), value       :: num_dims, n_omega
        real(c_double), value       :: delta, kappa, theta_hom, noise_photons
        real(c_double), intent(in)  :: omega_m(num_dims), gamma_m(num_dims)
        real(c_double), intent(in)  :: g_light(num_dims), phase(num_dims), n_bath(num_dims)
        real(c_double), intent(in)  :: g_mech_c(num_dims, num_dims)
        real(c_double), intent(in)  :: omega_grid(n_omega)
        real(c_double), intent(out) :: S_hh(n_omega), S_het(n_omega)
        real(c_double), intent(out) :: S_pos(num_dims, n_omega)
        real(c_double), intent(out) :: S_x1y1_re(n_omega)
        integer(c_int), intent(out) :: info

        type(cavity_system) :: sys
        integer :: lapack_info

        call pack_cavity_system(num_dims, delta, kappa, theta_hom, noise_photons, &
                                omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, sys)
        call compute_hybridisation_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, lapack_info)
        info = int(lapack_info, c_int)
        call deallocate_cavity_system(sys)
    end subroutine levisim_cavity_hybrid_spectra

    subroutine levisim_cavity_drift_eigenvalues( &
        num_dims, delta, kappa, theta_hom, noise_photons, &
        omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, &
        eig_re, eig_im, info) &
        bind(C, name="levisim_cavity_drift_eigenvalues")

        integer(c_int), value       :: num_dims
        real(c_double), value       :: delta, kappa, theta_hom, noise_photons
        real(c_double), intent(in)  :: omega_m(num_dims), gamma_m(num_dims)
        real(c_double), intent(in)  :: g_light(num_dims), phase(num_dims), n_bath(num_dims)
        real(c_double), intent(in)  :: g_mech_c(num_dims, num_dims)
        real(c_double), intent(out) :: eig_re(2 * num_dims + 2)
        real(c_double), intent(out) :: eig_im(2 * num_dims + 2)
        integer(c_int), intent(out) :: info

        type(cavity_system) :: sys
        complex(dp) :: eigs(2 * num_dims + 2)
        integer :: lapack_info

        call pack_cavity_system(num_dims, delta, kappa, theta_hom, noise_photons, &
                                omega_m, gamma_m, g_light, phase, n_bath, g_mech_c, sys)
        call compute_drift_eigenvalues(sys, eigs, lapack_info)
        eig_re = real(eigs, dp)
        eig_im = aimag(eigs)
        info   = int(lapack_info, c_int)
        call deallocate_cavity_system(sys)
    end subroutine levisim_cavity_drift_eigenvalues

end module levisim_c_api
