!> Analytic multi-particle coherent-scattering cavity Quantum Linear Theory (QLT) spectra.
!>
!> Implements both methods used in `levisim` and the coherent-scattering cavity web lab:
!>   1. Linear Amplifier Model (LAM): solves (-i*omega*I - A) * C = diag(sqrt(gamma)) directly
!>      via LAPACK ZGESV for all (2*num_dims + 2) operators.
!>   2. Numerical Hybridisation: traces out the cavity field to form the (num_dims x num_dims)
!>      derangement matrix D = I - R, solves D * X = X_1D via LAPACK ZGESV, and reconstructs
!>      the intracavity and output light noise vectors.
!>   3. Linear stability eigenvalues of the drift matrix A via LAPACK ZGEEV.
module levisim_cavity_spectra
    use levisim_constants, only: dp, imag_i, c_zero, c_one
    implicit none
    private

    public :: cavity_system
    public :: allocate_cavity_system
    public :: deallocate_cavity_system
    public :: chi_func
    public :: chi_star_func
    public :: build_drift_matrix
    public :: compute_lam_spectra
    public :: compute_hybridisation_spectra
    public :: compute_drift_eigenvalues

    ! Explicit interfaces to LAPACK routines
    interface
        subroutine zgesv(n, nrhs, a, lda, ipiv, b, ldb, info)
            import :: dp
            integer, intent(in)        :: n, nrhs, lda, ldb
            complex(dp), intent(inout) :: a(lda, *), b(ldb, *)
            integer, intent(out)       :: ipiv(*), info
        end subroutine zgesv

        subroutine zgeev(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info)
            import :: dp
            character(len=1), intent(in) :: jobvl, jobvr
            integer, intent(in)          :: n, lda, ldvl, ldvr, lwork
            complex(dp), intent(inout)   :: a(lda, *)
            complex(dp), intent(out)     :: w(*), vl(ldvl, *), vr(ldvr, *), work(*)
            real(dp), intent(out)        :: rwork(*)
            integer, intent(out)         :: info
        end subroutine zgeev
    end interface

    type :: cavity_system
        integer  :: num_dims      = 0       !< Total mechanical modes N_dim = num_traps * axes_per_trap
        integer  :: num_ops       = 2       !< Total operators 2 * num_dims + 2
        real(dp) :: delta         = 0.0_dp  !< Cavity detuning Delta [rad/s]
        real(dp) :: kappa         = 0.0_dp  !< Cavity linewidth kappa [rad/s]
        real(dp) :: theta_hom     = 0.0_dp  !< Homodyne local-oscillator angle [rad]
        real(dp) :: noise_photons = 0.0_dp  !< Optical input noise photons (0 for shot noise)
        real(dp), allocatable :: omega_m(:)   !< Mechanical frequencies Omega_j [rad/s], (num_dims)
        real(dp), allocatable :: gamma_m(:)   !< Mechanical dampings Gamma_j [rad/s], (num_dims)
        real(dp), allocatable :: g_light(:)   !< Real light-mech couplings g_j [rad/s], (num_dims)
        real(dp), allocatable :: phase(:)     !< Tweezer phases phi_j [rad], (num_dims)
        real(dp), allocatable :: n_bath(:)    !< Bath phonon occupations n_j, (num_dims)
        real(dp), allocatable :: g_mech(:,:)  !< Mech-mech coupling matrix g_jk [rad/s], (num_dims, num_dims)
    end type cavity_system

contains

    subroutine allocate_cavity_system(sys, num_dims)
        type(cavity_system), intent(out) :: sys
        integer, intent(in)              :: num_dims

        sys%num_dims = num_dims
        sys%num_ops  = 2 * num_dims + 2
        allocate(sys%omega_m(num_dims))
        allocate(sys%gamma_m(num_dims))
        allocate(sys%g_light(num_dims))
        allocate(sys%phase(num_dims))
        allocate(sys%n_bath(num_dims))
        allocate(sys%g_mech(num_dims, num_dims))

        sys%omega_m = 0.0_dp
        sys%gamma_m = 0.0_dp
        sys%g_light = 0.0_dp
        sys%phase   = 0.0_dp
        sys%n_bath  = 0.0_dp
        sys%g_mech  = 0.0_dp
    end subroutine allocate_cavity_system

    subroutine deallocate_cavity_system(sys)
        type(cavity_system), intent(inout) :: sys
        if (allocated(sys%omega_m)) deallocate(sys%omega_m)
        if (allocated(sys%gamma_m)) deallocate(sys%gamma_m)
        if (allocated(sys%g_light)) deallocate(sys%g_light)
        if (allocated(sys%phase))   deallocate(sys%phase)
        if (allocated(sys%n_bath))  deallocate(sys%n_bath)
        if (allocated(sys%g_mech))  deallocate(sys%g_mech)
        sys%num_dims = 0
        sys%num_ops  = 0
    end subroutine deallocate_cavity_system

    !> Susceptibility chi(omega) = 1 / (damping/2 - i*(omega - resonance)).
    pure function chi_func(omega, resonance, damping) result(chi)
        real(dp), intent(in) :: omega, resonance, damping
        complex(dp)          :: chi
        real(dp)             :: half_g, dw, inv_norm

        half_g   = 0.5_dp * damping
        dw       = omega - resonance
        inv_norm = 1.0_dp / (half_g * half_g + dw * dw)
        chi      = cmplx(half_g * inv_norm, dw * inv_norm, kind=dp)
    end function chi_func

    !> Conjugate susceptibility chi*(-omega) = 1 / (damping/2 - i*(omega + resonance)).
    pure function chi_star_func(omega, resonance, damping) result(chi_s)
        real(dp), intent(in) :: omega, resonance, damping
        complex(dp)          :: chi_s
        real(dp)             :: half_g, dw, inv_norm

        half_g   = 0.5_dp * damping
        dw       = -omega - resonance
        inv_norm = 1.0_dp / (half_g * half_g + dw * dw)
        chi_s    = cmplx(half_g * inv_norm, -dw * inv_norm, kind=dp)
    end function chi_star_func

    !> Assemble the (num_ops x num_ops) complex drift matrix A, input noise scales c_in,
    !> and quantum noise occupation factors qfac = [n_ph+1, n_ph, n_1+1, n_1, ...].
    pure subroutine build_drift_matrix(sys, A, c_in, qfac)
        type(cavity_system), intent(in) :: sys
        complex(dp), intent(out)        :: A(sys%num_ops, sys%num_ops)
        real(dp), intent(out)           :: c_in(sys%num_ops)
        real(dp), intent(out)           :: qfac(sys%num_ops)

        integer     :: d, k, ai, ci, ak, ck
        complex(dp) :: G_j, G_j_star, iG, iG_star, igjk

        A = c_zero
        c_in = 0.0_dp
        qfac = 0.0_dp

        ! Cavity optical mode (a, a^dagger)
        A(1, 1) = cmplx(-0.5_dp * sys%kappa,  sys%delta, kind=dp)
        A(2, 2) = cmplx(-0.5_dp * sys%kappa, -sys%delta, kind=dp)
        c_in(1) = sqrt(max(0.0_dp, sys%kappa))
        c_in(2) = c_in(1)
        qfac(1) = sys%noise_photons + 1.0_dp
        qfac(2) = sys%noise_photons

        do d = 1, sys%num_dims
            ai = 2 + 2 * d - 1   ! annihilation b_d
            ci = ai + 1          ! creation b_d^dagger

            c_in(ai) = sqrt(max(0.0_dp, sys%gamma_m(d)))
            c_in(ci) = c_in(ai)
            qfac(ai) = sys%n_bath(d) + 1.0_dp
            qfac(ci) = sys%n_bath(d)

            G_j      = sys%g_light(d) * cmplx(cos(sys%phase(d)), sin(sys%phase(d)), kind=dp)
            G_j_star = conjg(G_j)
            iG       = imag_i * G_j
            iG_star  = imag_i * G_j_star

            ! Light rows coupled to mechanical position q_d = b_d + b_d^dagger
            A(1, ai) =  iG
            A(1, ci) =  iG
            A(2, ai) = -iG_star
            A(2, ci) = -iG_star

            ! Mechanical annihilation row b_d
            A(ai, 1)  = iG_star
            A(ai, 2)  = iG
            A(ai, ai) = cmplx(-0.5_dp * sys%gamma_m(d), -sys%omega_m(d), kind=dp)

            ! Mechanical creation row b_d^dagger
            A(ci, 1)  = -iG_star
            A(ci, 2)  = -iG
            A(ci, ci) = cmplx(-0.5_dp * sys%gamma_m(d),  sys%omega_m(d), kind=dp)

            ! Mechanical-mechanical couplings g_jk
            do k = 1, sys%num_dims
                if (k == d) cycle
                if (abs(sys%g_mech(d, k)) <= 0.0_dp) cycle
                ak = 2 + 2 * k - 1
                ck = ak + 1
                igjk = cmplx(0.0_dp, sys%g_mech(d, k), kind=dp)
                A(ai, ak) =  igjk
                A(ai, ck) =  igjk
                A(ci, ak) = -igjk
                A(ci, ck) = -igjk
            end do
        end do
    end subroutine build_drift_matrix

    !> Compute optical (S_hh, S_het) and motional (S_pos, Re S_x1y1) spectra via exact LAM.
    !> S_x1y1_re is that of dimensions 1 and 2, which are x1 and y1 in the usual order x1, y1, (z1,) x2, ...
    !> `S_pos` has Fortran shape (num_dims, n_omega), matching C-order (n_omega, num_dims).
    subroutine compute_lam_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, info)
        type(cavity_system), intent(in) :: sys
        integer, intent(in)             :: n_omega
        real(dp), intent(in)            :: omega_grid(n_omega)
        real(dp), intent(out)           :: S_hh(n_omega)
        real(dp), intent(out)           :: S_het(n_omega)
        real(dp), intent(out)           :: S_pos(sys%num_dims, n_omega)
        real(dp), intent(out)           :: S_x1y1_re(n_omega)
        integer, intent(out)            :: info

        integer     :: n, d, i, j, k, ai, ci, ipiv(sys%num_ops)
        real(dp)    :: c_in(sys%num_ops), qfac(sys%num_ops)
        real(dp)    :: sqrt_kappa, cos_h, sin_h, psd, shh, shet, csd_re
        complex(dp) :: A(sys%num_ops, sys%num_ops)
        complex(dp) :: M(sys%num_ops, sys%num_ops)
        complex(dp) :: Cmat(sys%num_ops, sys%num_ops)
        complex(dp) :: a_out, a_dag_out, h_val, q_val, q1, q2

        n = sys%num_ops
        call build_drift_matrix(sys, A, c_in, qfac)

        sqrt_kappa = sqrt(max(0.0_dp, sys%kappa))
        cos_h      = cos(sys%theta_hom)
        sin_h      = sin(sys%theta_hom)
        info       = 0

        do k = 1, n_omega
            ! Build M = -i*omega*I - A and RHS = diag(c_in)
            M = -A
            Cmat = c_zero
            do i = 1, n
                M(i, i)    = M(i, i) - cmplx(0.0_dp, omega_grid(k), kind=dp)
                Cmat(i, i) = cmplx(c_in(i), 0.0_dp, kind=dp)
            end do

            call zgesv(n, n, M, n, ipiv, Cmat, n, info)
            if (info /= 0) return

            ! Optical output spectra S_hh & S_het
            shh  = 0.0_dp
            shet = 0.0_dp
            do j = 1, n
                a_out     = -sqrt_kappa * Cmat(1, j)
                a_dag_out = -sqrt_kappa * Cmat(2, j)
                if (j == 1) a_out     = a_out + c_one
                if (j == 2) a_dag_out = a_dag_out + c_one

                shet = shet + qfac(j) * (real(a_out, dp)**2 + aimag(a_out)**2)

                h_val = (a_out + a_dag_out) * cos_h + imag_i * (a_out - a_dag_out) * sin_h
                shh   = shh + qfac(j) * (real(h_val, dp)**2 + aimag(h_val)**2)
            end do
            S_hh(k)  = shh
            S_het(k) = shet

            ! Position PSDs for all dimensions
            do d = 1, sys%num_dims
                ai  = 2 + 2 * d - 1
                ci  = ai + 1
                psd = 0.0_dp
                do j = 1, n
                    q_val = Cmat(ai, j) + Cmat(ci, j)
                    psd   = psd + qfac(j) * (real(q_val, dp)**2 + aimag(q_val)**2)
                end do
                S_pos(d, k) = psd
            end do

            ! Real part of the cross-spectrum of dimensions 1 and 2 (when at least 2 dimensions exist)
            if (sys%num_dims >= 2) then
                csd_re = 0.0_dp
                do j = 1, n
                    q1 = Cmat(3, j) + Cmat(4, j)
                    q2 = Cmat(5, j) + Cmat(6, j)
                    csd_re = csd_re + qfac(j) * (real(q1, dp) * real(q2, dp) + aimag(q1) * aimag(q2))
                end do
                S_x1y1_re(k) = csd_re
            else
                S_x1y1_re(k) = 0.0_dp
            end if
        end do
    end subroutine compute_lam_spectra

    !> Compute optical and motional spectra via Numerical Hybridisation (D * X = X_1D).
    !> Fixes all bugs from the legacy NoiseVec2D.f90 / PSD.f90 implementation:
    !>   - supports arbitrary num_dims (not hardcoded 8x2)
    !>   - uses per-mode gamma_m(d) instead of scalar Gamma_M_array(1,1)
    !>   - applies full complex coupling G_d = g_d * exp(i * phase_d) in X_1D, D, and a_out/a_dag_out
    !>   - solves D * X = X_1D directly via ZGESV (no explicit matrix inversion)
    subroutine compute_hybridisation_spectra(sys, n_omega, omega_grid, S_hh, S_het, S_pos, S_x1y1_re, info)
        type(cavity_system), intent(in) :: sys
        integer, intent(in)             :: n_omega
        real(dp), intent(in)            :: omega_grid(n_omega)
        real(dp), intent(out)           :: S_hh(n_omega)
        real(dp), intent(out)           :: S_het(n_omega)
        real(dp), intent(out)           :: S_pos(sys%num_dims, n_omega)
        real(dp), intent(out)           :: S_x1y1_re(n_omega)
        integer, intent(out)            :: info

        integer     :: nd, nops, d, d2, j, k, ai, ci, ipiv(sys%num_dims)
        real(dp)    :: qfac(sys%num_ops), sqrt_gamma(sys%num_dims)
        real(dp)    :: sqrt_kappa, cos_h, sin_h, omega, shh, shet, psd, csd_re
        complex(dp) :: G_vec(sys%num_dims), G_star(sys%num_dims)
        complex(dp) :: chi_c, chi_c_s, eta_0
        complex(dp) :: chi_m(sys%num_dims), chi_m_s(sys%num_dims)
        complex(dp) :: eta_m(sys%num_dims), m_norm(sys%num_dims)
        complex(dp) :: Dmat(sys%num_dims, sys%num_dims)
        complex(dp) :: Xmat(sys%num_dims, sys%num_ops)
        complex(dp) :: G_eff, a_int, a_dag_int, a_out, a_dag_out, h_val

        nd   = sys%num_dims
        nops = sys%num_ops
        sqrt_kappa = sqrt(max(0.0_dp, sys%kappa))
        cos_h      = cos(sys%theta_hom)
        sin_h      = sin(sys%theta_hom)
        info       = 0

        qfac(1) = sys%noise_photons + 1.0_dp
        qfac(2) = sys%noise_photons
        do d = 1, nd
            sqrt_gamma(d) = sqrt(max(0.0_dp, sys%gamma_m(d)))
            G_vec(d)      = sys%g_light(d) * cmplx(cos(sys%phase(d)), sin(sys%phase(d)), kind=dp)
            G_star(d)     = conjg(G_vec(d))
            qfac(2 + 2*d - 1) = sys%n_bath(d) + 1.0_dp
            qfac(2 + 2*d)     = sys%n_bath(d)
        end do

        do k = 1, n_omega
            omega   = omega_grid(k)
            chi_c   = chi_func(omega, -sys%delta, sys%kappa)
            chi_c_s = chi_star_func(omega, -sys%delta, sys%kappa)
            eta_0   = chi_c - chi_c_s

            Xmat = c_zero
            do d = 1, nd
                chi_m(d)   = chi_func(omega, sys%omega_m(d), sys%gamma_m(d))
                chi_m_s(d) = chi_star_func(omega, sys%omega_m(d), sys%gamma_m(d))
                eta_m(d)   = chi_m(d) - chi_m_s(d)
                m_norm(d)  = c_one + (sys%g_light(d)**2) * eta_m(d) * eta_0

                ! 1D solution q_1D(d, :)
                Xmat(d, 1) = imag_i * sqrt_kappa * eta_m(d) * G_star(d) * chi_c   / m_norm(d)
                Xmat(d, 2) = imag_i * sqrt_kappa * eta_m(d) * G_vec(d)  * chi_c_s / m_norm(d)
                ai = 2 + 2 * d - 1
                ci = ai + 1
                Xmat(d, ai) = sqrt_gamma(d) * chi_m(d)   / m_norm(d)
                Xmat(d, ci) = sqrt_gamma(d) * chi_m_s(d) / m_norm(d)
            end do

            ! Build derangement matrix D = I - R
            Dmat = c_zero
            do d = 1, nd
                Dmat(d, d) = c_one
                do d2 = 1, nd
                    if (d2 == d) cycle
                    G_eff = cmplx(sys%g_mech(d, d2), 0.0_dp, kind=dp) &
                          + imag_i * (G_star(d) * G_vec(d2) * chi_c - G_vec(d) * G_star(d2) * chi_c_s)
                    Dmat(d, d2) = -imag_i * G_eff * eta_m(d) / m_norm(d)
                end do
            end do

            ! Solve D * X = X_1D in place -> Xmat holds hybridised position noise vectors
            call zgesv(nd, nops, Dmat, nd, ipiv, Xmat, nd, info)
            if (info /= 0) return

            ! Position PSDs
            do d = 1, nd
                psd = 0.0_dp
                do j = 1, nops
                    psd = psd + qfac(j) * (real(Xmat(d, j), dp)**2 + aimag(Xmat(d, j))**2)
                end do
                S_pos(d, k) = psd
            end do

            ! Real part of the cross-spectrum of dimensions 1 and 2 (when at least 2 dimensions exist)
            if (nd >= 2) then
                csd_re = 0.0_dp
                do j = 1, nops
                    csd_re = csd_re + qfac(j) * ( &
                        real(Xmat(1, j), dp) * real(Xmat(2, j), dp) + &
                        aimag(Xmat(1, j)) * aimag(Xmat(2, j)) )
                end do
                S_x1y1_re(k) = csd_re
            else
                S_x1y1_re(k) = 0.0_dp
            end if

            ! Reconstruct intracavity and output light noise vectors:
            !   a(w)   = chi_C(w)   * [ i * sum_d G_d   * q_d(w) + sqrt(kappa) * a_in ]
            !   a^+(w) = chi_C*(-w) * [-i * sum_d G_d^* * q_d(w) + sqrt(kappa) * a_in^+ ]
            !   a_out  = a_in - sqrt(kappa) * a
            shh  = 0.0_dp
            shet = 0.0_dp
            do j = 1, nops
                a_int     = c_zero
                a_dag_int = c_zero
                do d = 1, nd
                    a_int     = a_int     + G_vec(d)  * Xmat(d, j)
                    a_dag_int = a_dag_int + G_star(d) * Xmat(d, j)
                end do
                a_int     = chi_c   * ( imag_i * a_int)
                a_dag_int = chi_c_s * (-imag_i * a_dag_int)
                if (j == 1) a_int     = a_int     + sqrt_kappa * chi_c
                if (j == 2) a_dag_int = a_dag_int + sqrt_kappa * chi_c_s

                a_out     = -sqrt_kappa * a_int
                a_dag_out = -sqrt_kappa * a_dag_int
                if (j == 1) a_out     = a_out     + c_one
                if (j == 2) a_dag_out = a_dag_out + c_one

                shet = shet + qfac(j) * (real(a_out, dp)**2 + aimag(a_out)**2)

                h_val = (a_out + a_dag_out) * cos_h + imag_i * (a_out - a_dag_out) * sin_h
                shh   = shh + qfac(j) * (real(h_val, dp)**2 + aimag(h_val)**2)
            end do
            S_hh(k)  = shh
            S_het(k) = shet
        end do
    end subroutine compute_hybridisation_spectra

    !> Compute all complex eigenvalues of the drift matrix A via LAPACK ZGEEV.
    subroutine compute_drift_eigenvalues(sys, eigvals, info)
        type(cavity_system), intent(in) :: sys
        complex(dp), intent(out)        :: eigvals(sys%num_ops)
        integer, intent(out)            :: info

        integer     :: n, lwork
        real(dp)    :: c_in(sys%num_ops), qfac(sys%num_ops), rwork(2 * sys%num_ops)
        complex(dp) :: A(sys%num_ops, sys%num_ops), vl(1, 1), vr(1, 1)
        complex(dp), allocatable :: work(:)
        complex(dp) :: work_query(1)

        n = sys%num_ops
        call build_drift_matrix(sys, A, c_in, qfac)

        ! Workspace query
        call zgeev('N', 'N', n, A, n, eigvals, vl, 1, vr, 1, work_query, -1, rwork, info)
        if (info /= 0) return

        lwork = max(2 * n, int(real(work_query(1), dp)))
        allocate(work(lwork))
        call zgeev('N', 'N', n, A, n, eigvals, vl, 1, vr, 1, work, lwork, rwork, info)
        deallocate(work)
    end subroutine compute_drift_eigenvalues

end module levisim_cavity_spectra
