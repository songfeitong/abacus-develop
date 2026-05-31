#include "esolver_gethso.h"

#include "source_base/global_variable.h"
#include "source_base/timer.h"
#include "source_cell/module_neighbor/sltk_atom_arrange.h"
#include "source_cell/module_neighbor/sltk_grid_driver.h"
#include "source_estate/elecstate_lcao.h"
#include "source_estate/read_pseudo.h"
#include "source_io/module_hs/write_HS_R.h"
#include "source_io/module_output/print_info.h"
#include "source_lcao/LCAO_domain.h"
#include "source_lcao/module_hcontainer/atom_pair.h"
#include "source_lcao/module_hcontainer/hcontainer_funcs.h"
#include "source_main/version.h"

#ifdef COMMIT_INFO
#include "commit.h"
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <fstream>
#ifdef _OPENMP
#include <unordered_set>
#endif
#include <unordered_map>
#include <vector>

namespace
{

using Complex = std::complex<double>;

struct ProjectorCoeff
{
    ProjectorCoeff(const int p1_in, const int p2_in, const Complex& value_in)
        : p1(p1_in), p2(p2_in), value(value_in)
    {
    }

    int p1 = 0;
    int p2 = 0;
    Complex value = Complex(0.0, 0.0);
};

using ProjectorCoeffTable = std::array<std::vector<ProjectorCoeff>, 4>;

enum class NonlocalCoeffMode
{
    Total,
    Scalar,
    SocResidual
};

const char* abacus_version()
{
#ifdef VERSION
    return VERSION;
#else
    return "unknown";
#endif
}

const char* abacus_commit()
{
#ifdef COMMIT_INFO
    return COMMIT;
#else
    return "unknown";
#endif
}

void validate_gethso_input(const Input_para& inp)
{
    if (inp.basis_type != "lcao")
    {
        ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso requires basis_type = lcao.");
    }
    if (PARAM.globalv.gamma_only_local)
    {
        ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso is not implemented for gamma_only.");
    }
    if (inp.nspin != 4 || !inp.lspinorb)
    {
        ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso requires nspin = 4 and lspinorb = 1.");
    }
    if (!inp.vnl_in_h)
    {
        ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso requires vnl_in_h = 1.");
    }
}

void validate_soc_pseudopotentials(const UnitCell& ucell)
{
    for (int it = 0; it < ucell.ntype; ++it)
    {
        const Atom_pseudo& pp = ucell.atoms[it].ncpp;
        if (pp.pp_type != "NC")
        {
            ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso supports norm-conserving pseudopotentials only.");
        }
        if (!pp.has_so)
        {
            ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso requires full-relativistic pseudopotentials with SOC.");
        }
        if (pp.nbeta <= 0 || pp.nh <= 0)
        {
            ModuleBase::WARNING_QUIT("ESolver_GetHSO", "calculation get_hso requires nonlocal beta projectors.");
        }
    }
}

void validate_projector_tables(const UnitCell& ucell, const TwoCenterBundle& two_center_bundle)
{
    if (two_center_bundle.overlap_orb_beta == nullptr)
    {
        ModuleBase::WARNING_QUIT("ESolver_GetHSO", "AO-projector overlap table was not initialized.");
    }
    for (int it = 0; it < ucell.ntype; ++it)
    {
        if (ucell.atoms[it].ncpp.nproj_soc <= 0)
        {
            ModuleBase::WARNING_QUIT("ESolver_GetHSO", "SOC projector coefficient matrix was not initialized.");
        }
    }
}

Complex nonlocal_coeff(const Atom_pseudo& pp, const int is, const int p1, const int p2, const NonlocalCoeffMode mode)
{
    const Complex trace = 0.5 * (pp.d_so(0, p1, p2) + pp.d_so(3, p1, p2));
    if (mode == NonlocalCoeffMode::Total)
    {
        return pp.d_so(is, p1, p2);
    }
    if (mode == NonlocalCoeffMode::Scalar)
    {
        return (is == 0 || is == 3) ? trace : Complex(0.0, 0.0);
    }
    if (is == 0)
    {
        return pp.d_so(0, p1, p2) - trace;
    }
    if (is == 3)
    {
        return pp.d_so(3, p1, p2) - trace;
    }
    return pp.d_so(is, p1, p2);
}

std::vector<ProjectorCoeffTable> build_coeff_tables(const UnitCell& ucell, const NonlocalCoeffMode mode)
{
    ModuleBase::timer::start("ESolver_GetHSO", "build_coeff_tables");
    constexpr double coeff_threshold = 1.0e-12;
    std::vector<ProjectorCoeffTable> tables(ucell.ntype);

    for (int it = 0; it < ucell.ntype; ++it)
    {
        const Atom_pseudo& pp = ucell.atoms[it].ncpp;
        for (int is = 0; is < 4; ++is)
        {
            auto& coeffs = tables[it][is];
            coeffs.reserve(pp.non_zero_count_soc[is]);
            for (int p1 = 0; p1 < pp.nproj_soc; ++p1)
            {
                for (int p2 = 0; p2 < pp.nproj_soc; ++p2)
                {
                    const Complex coeff = nonlocal_coeff(pp, is, p1, p2, mode);
                    if (std::abs(coeff) > coeff_threshold)
                    {
                        coeffs.push_back({p1, p2, coeff});
                    }
                }
            }
        }
    }

    ModuleBase::timer::end("ESolver_GetHSO", "build_coeff_tables");
    return tables;
}

std::vector<AdjacentAtomInfo> initialize_hso_container(const UnitCell& ucell,
                                                       const Grid_Driver& grid,
                                                       const Parallel_Orbitals& pv,
                                                       const std::vector<double>& orb_cutoffs,
                                                       hamilt::HContainer<Complex>& hso)
{
    ModuleBase::timer::start("ESolver_GetHSO", "initialize_hso_container");
    std::vector<AdjacentAtomInfo> adjs_all;
    adjs_all.reserve(ucell.nat);

    for (int iat0 = 0; iat0 < ucell.nat; ++iat0)
    {
        const ModuleBase::Vector3<double> tau0 = ucell.get_tau(iat0);
        int T0 = 0;
        int I0 = 0;
        ucell.iat2iait(iat0, &I0, &T0);

        AdjacentAtomInfo adjs;
        grid.Find_atom(ucell, tau0, T0, I0, &adjs);

        std::vector<bool> is_adj(adjs.adj_num + 1, false);
        for (int ad = 0; ad < adjs.adj_num + 1; ++ad)
        {
            const int T1 = adjs.ntype[ad];
            const int I1 = adjs.natom[ad];
            const int iat1 = ucell.itia2iat(T1, I1);
            const ModuleBase::Vector3<int>& R_index = adjs.box[ad];
            if (ucell.cal_dtau(iat0, iat1, R_index).norm() * ucell.lat0
                < orb_cutoffs[T1] + ucell.infoNL.Beta[T0].get_rcut_max())
            {
                is_adj[ad] = true;
            }
        }
        filter_adjs(is_adj, adjs);

        for (int ad1 = 0; ad1 < adjs.adj_num + 1; ++ad1)
        {
            const int T1 = adjs.ntype[ad1];
            const int I1 = adjs.natom[ad1];
            const int iat1 = ucell.itia2iat(T1, I1);
            const ModuleBase::Vector3<int>& R_index1 = adjs.box[ad1];
            for (int ad2 = 0; ad2 < adjs.adj_num + 1; ++ad2)
            {
                const int T2 = adjs.ntype[ad2];
                const int I2 = adjs.natom[ad2];
                const int iat2 = ucell.itia2iat(T2, I2);
                const ModuleBase::Vector3<int>& R_index2 = adjs.box[ad2];
                if (pv.get_col_size(iat2) <= 0 || pv.get_row_size(iat1) <= 0)
                {
                    continue;
                }
                hamilt::AtomPair<Complex> atom_pair(iat1,
                                                    iat2,
                                                    R_index2.x - R_index1.x,
                                                    R_index2.y - R_index1.y,
                                                    R_index2.z - R_index1.z,
                                                    &pv);
                hso.insert_pair(atom_pair);
            }
        }
        adjs_all.push_back(adjs);
    }

    hso.allocate(nullptr, true);
    ModuleBase::timer::end("ESolver_GetHSO", "initialize_hso_container");
    return adjs_all;
}

void cal_hso_ijr(const UnitCell& ucell,
                 const int iat1,
                 const int iat2,
                 const Parallel_Orbitals& pv,
                 const std::unordered_map<int, std::vector<double>>& nlm1_all,
                 const std::unordered_map<int, std::vector<double>>& nlm2_all,
                 const ProjectorCoeffTable& coeff_table,
                 Complex* data_pointer)
{
    const int npol = ucell.get_npol();

    const std::vector<int> row_indexes = pv.get_indexes_row(iat1);
    const std::vector<int> col_indexes = pv.get_indexes_col(iat2);

    std::vector<int> step_trace(npol * npol, 0);
    for (int is1 = 0; is1 < npol; ++is1)
    {
        for (int is2 = 0; is2 < npol; ++is2)
        {
            step_trace[is1 * npol + is2] = static_cast<int>(col_indexes.size()) * is1 + is2;
        }
    }

    for (int iw1l = 0; iw1l < row_indexes.size(); iw1l += npol)
    {
        const std::vector<double>& nlm1 = nlm1_all.at(row_indexes[iw1l]);
        for (int iw2l = 0; iw2l < col_indexes.size(); iw2l += npol)
        {
            const std::vector<double>& nlm2 = nlm2_all.at(col_indexes[iw2l]);
            for (int is = 0; is < npol * npol; ++is)
            {
                Complex value = Complex(0.0, 0.0);
                for (const ProjectorCoeff& coeff : coeff_table[is])
                {
                    value += nlm1[coeff.p1] * nlm2[coeff.p2] * coeff.value;
                }
                data_pointer[step_trace[is]] += value;
            }
            data_pointer += npol;
        }
        data_pointer += (npol - 1) * col_indexes.size();
    }
}

void assemble_hso(const UnitCell& ucell,
                  const TwoCenterIntegrator& intor,
                  const Parallel_Orbitals& pv,
                  const std::vector<AdjacentAtomInfo>& adjs_all,
                  const std::vector<ProjectorCoeffTable>& coeff_tables,
                  hamilt::HContainer<Complex>& hso)
{
    ModuleBase::timer::start("ESolver_GetHSO", "assemble_hso");
    const int npol = ucell.get_npol();

#ifdef _OPENMP
#pragma omp parallel
    {
        std::unordered_set<int> atom_row_list;
#pragma omp for
        for (int iat = 0; iat < ucell.nat; ++iat)
        {
            atom_row_list.insert(iat);
        }
        if (!atom_row_list.empty())
        {
#endif
        for (int iat0 = 0; iat0 < ucell.nat; ++iat0)
        {
            const ModuleBase::Vector3<double> tau0 = ucell.get_tau(iat0);
            int T0 = 0;
            int I0 = 0;
            ucell.iat2iait(iat0, &I0, &T0);
            const AdjacentAtomInfo& adjs = adjs_all[iat0];

            std::vector<std::unordered_map<int, std::vector<double>>> nlm_tot(adjs.adj_num + 1);
            for (int ad = 0; ad < adjs.adj_num + 1; ++ad)
            {
                const int T1 = adjs.ntype[ad];
                const int I1 = adjs.natom[ad];
                const int iat1 = ucell.itia2iat(T1, I1);
                const ModuleBase::Vector3<double>& tau1 = adjs.adjacent_tau[ad];
                const Atom* atom1 = &ucell.atoms[T1];

                std::vector<int> all_indexes = pv.get_indexes_row(iat1);
#ifdef _OPENMP
                if (atom_row_list.find(iat1) == atom_row_list.end())
                {
                    all_indexes.clear();
                }
#endif
                std::vector<int> col_indexes = pv.get_indexes_col(iat1);
                all_indexes.insert(all_indexes.end(), col_indexes.begin(), col_indexes.end());
                std::sort(all_indexes.begin(), all_indexes.end());
                all_indexes.erase(std::unique(all_indexes.begin(), all_indexes.end()), all_indexes.end());

                for (int iw1l = 0; iw1l < all_indexes.size(); iw1l += npol)
                {
                    const int iw1 = all_indexes[iw1l] / npol;
                    const int L1 = atom1->iw2l[iw1];
                    const int N1 = atom1->iw2n[iw1];
                    const int m1 = atom1->iw2m[iw1];
                    const int M1 = (m1 % 2 == 0) ? -m1 / 2 : (m1 + 1) / 2;

                    std::vector<std::vector<double>> nlm;
                    const ModuleBase::Vector3<double> dtau = tau0 - tau1;
                    intor.snap(T1, L1, N1, M1, T0, dtau * ucell.lat0, false, nlm);
                    nlm_tot[ad].insert({all_indexes[iw1l], nlm[0]});
                }
            }

            for (int ad1 = 0; ad1 < adjs.adj_num + 1; ++ad1)
            {
                const int T1 = adjs.ntype[ad1];
                const int I1 = adjs.natom[ad1];
                const int iat1 = ucell.itia2iat(T1, I1);
#ifdef _OPENMP
                if (atom_row_list.find(iat1) == atom_row_list.end())
                {
                    continue;
                }
#endif
                const ModuleBase::Vector3<int>& R_index1 = adjs.box[ad1];
                for (int ad2 = 0; ad2 < adjs.adj_num + 1; ++ad2)
                {
                    const int T2 = adjs.ntype[ad2];
                    const int I2 = adjs.natom[ad2];
                    const int iat2 = ucell.itia2iat(T2, I2);
                    const ModuleBase::Vector3<int>& R_index2 = adjs.box[ad2];
                    const ModuleBase::Vector3<int> R_vector(R_index2.x - R_index1.x,
                                                            R_index2.y - R_index1.y,
                                                            R_index2.z - R_index1.z);
                    hamilt::BaseMatrix<Complex>* matrix
                        = hso.find_matrix(iat1, iat2, R_vector.x, R_vector.y, R_vector.z);
                    if (matrix != nullptr)
                    {
                        cal_hso_ijr(ucell,
                                    iat1,
                                    iat2,
                                    pv,
                                    nlm_tot[ad1],
                                    nlm_tot[ad2],
                                    coeff_tables[T0],
                                    matrix->get_pointer());
                    }
                }
            }
        }
#ifdef _OPENMP
        }
    }
#endif
    ModuleBase::timer::end("ESolver_GetHSO", "assemble_hso");
}

void write_matrix_csr(const UnitCell& ucell,
                      const Parallel_Orbitals& pv,
                      hamilt::HContainer<Complex>& matrix,
                      const std::string& filename,
                      const std::string& label,
                      const std::string& message)
{
    ModuleBase::timer::start("ESolver_GetHSO", "write_matrix_csr");
    const int nbasis = matrix.get_nbasis();
    const std::string fname = PARAM.globalv.global_out_dir + filename;
    const int precision = PARAM.inp.out_mat_hs2[1];

#ifdef __MPI
    Parallel_Orbitals serialV;
    serialV.init(nbasis, nbasis, nbasis, pv.comm());
    serialV.set_serial(nbasis, nbasis);
    serialV.set_atomic_trace(ucell.get_iat2iwt(), ucell.nat, nbasis);
    hamilt::HContainer<Complex> matrix_serial(&serialV);
    hamilt::gatherParallels(matrix, &matrix_serial, 0);
    if (GlobalV::MY_RANK == 0)
    {
        ModuleIO::write_hcontainer_csr(fname, &ucell, precision, &matrix_serial, 0, 0, 1, label);
    }
#else
    ModuleIO::write_hcontainer_csr(fname, &ucell, precision, &matrix, 0, 0, 1, label);
#endif

    if (GlobalV::MY_RANK == 0)
    {
        std::cout << " " << message << " file is in " << fname << std::endl;
        GlobalV::ofs_running << " " << message << " file is in " << fname << std::endl;
    }
    ModuleBase::timer::end("ESolver_GetHSO", "write_matrix_csr");
}

void write_soc_meta(const bool write_debug_matrices)
{
    if (GlobalV::MY_RANK != 0)
    {
        return;
    }

    const std::string matrix_file = "hsocrs1_nao.csr";
    const std::string fname = PARAM.globalv.global_out_dir + "soc_meta.json";
    std::ofstream ofs(fname);
    ofs << "{\n";
    ofs << "  \"matrix_file\": \"" << matrix_file << "\",\n";
    ofs << "  \"matrix_kind\": \"real-space spinor SOC Hamiltonian\",\n";
    ofs << "  \"calculation\": \"get_hso\",\n";
    ofs << "  \"abacus_version\": \"" << abacus_version() << "\",\n";
    ofs << "  \"abacus_commit\": \"" << abacus_commit() << "\",\n";
    ofs << "  \"soc_definition\": \"projector-space spin-trace residual of Atom_pseudo::d_so\",\n";
    ofs << "  \"spin_block_order\": [\"up-up\", \"up-down\", \"down-up\", \"down-down\"],\n";
    ofs << "  \"npol\": 2,\n";
    if (write_debug_matrices)
    {
        ofs << "  \"debug_matrix_files\": [\"vnl_totalrs1_nao.csr\", \"vnl_scalarrs1_nao.csr\"]\n";
    }
    else
    {
        ofs << "  \"debug_matrix_files\": []\n";
    }
    ofs << "}\n";
    ofs.close();

    std::cout << " SOC metadata file is in " << fname << std::endl;
    GlobalV::ofs_running << " SOC metadata file is in " << fname << std::endl;
}

} // namespace

namespace ModuleESolver
{

ESolver_GetHSO::ESolver_GetHSO()
{
    this->classname = "ESolver_GetHSO";
    this->basisname = "LCAO";
}

ESolver_GetHSO::~ESolver_GetHSO()
{
}

void ESolver_GetHSO::before_all_runners(UnitCell& ucell, const Input_para& inp)
{
    ModuleBase::TITLE("ESolver_GetHSO", "before_all_runners");
    ModuleBase::timer::start("ESolver_GetHSO", "before_all_runners");

    validate_gethso_input(inp);

    elecstate::read_pseudo(GlobalV::ofs_running, ucell);
    validate_soc_pseudopotentials(ucell);

    if (ModuleSymmetry::Symmetry::symm_flag == 1)
    {
        ucell.symm.analy_sys(ucell.lat, ucell.st, ucell.atoms, GlobalV::ofs_running);
        ModuleBase::GlobalFunc::DONE(GlobalV::ofs_running, "SYMMETRY");
    }

    this->kv.set(ucell, ucell.symm, inp.kpoint_file, inp.nspin, ucell.G, ucell.latvec, GlobalV::ofs_running);
    ModuleBase::GlobalFunc::DONE(GlobalV::ofs_running, "INIT K-POINTS");

    ModuleIO::print_parameters(ucell, this->kv, inp);

    if (this->pelec == nullptr)
    {
        this->pelec = new elecstate::ElecStateLCAO<std::complex<double>>(&(this->chr),
                                                                         &(this->kv),
                                                                         this->kv.get_nks(),
                                                                         this->pw_big);
    }

    LCAO_domain::init_basis_lcao(this->pv,
                                 inp.onsite_radius,
                                 inp.lcao_ecut,
                                 inp.lcao_dk,
                                 inp.lcao_dr,
                                 inp.lcao_rmax,
                                 ucell,
                                 two_center_bundle_,
                                 orb_);

    validate_projector_tables(ucell, two_center_bundle_);

    ModuleBase::timer::end("ESolver_GetHSO", "before_all_runners");
}

void ESolver_GetHSO::runner(UnitCell& ucell, const int istep)
{
    ModuleBase::TITLE("ESolver_GetHSO", "runner");
    ModuleBase::timer::start("ESolver_GetHSO", "runner");

    double search_radius = atom_arrange::set_sr_NL(GlobalV::ofs_running,
                                                   PARAM.inp.out_level,
                                                   orb_.get_rcutmax_Phi(),
                                                   ucell.infoNL.get_rcutmax_Beta(),
                                                   PARAM.globalv.gamma_only_local);

    Grid_Driver gd;
    atom_arrange::search(PARAM.globalv.search_pbc,
                         GlobalV::ofs_running,
                         gd,
                         ucell,
                         search_radius,
                         PARAM.inp.test_atom_input);

    Record_adj RA;
    RA.for_2d(ucell, gd, this->pv, PARAM.globalv.gamma_only_local, orb_.cutoffs());

    hamilt::HContainer<Complex> hso(&this->pv);
    const std::vector<AdjacentAtomInfo> adjs_all
        = initialize_hso_container(ucell, gd, this->pv, orb_.cutoffs(), hso);

    const std::vector<ProjectorCoeffTable> hso_coeffs = build_coeff_tables(ucell, NonlocalCoeffMode::SocResidual);
    assemble_hso(ucell,
                 *(two_center_bundle_.overlap_orb_beta),
                 this->pv,
                 adjs_all,
                 hso_coeffs,
                 hso);
    write_matrix_csr(ucell, this->pv, hso, "hsocrs1_nao.csr", "H_SOC", "SOC matrix");

    const bool write_debug_matrices = PARAM.inp.out_mat_hs2[0];
    if (write_debug_matrices)
    {
        hamilt::HContainer<Complex> vnl_total(hso);
        const std::vector<ProjectorCoeffTable> total_coeffs = build_coeff_tables(ucell, NonlocalCoeffMode::Total);
        assemble_hso(ucell,
                     *(two_center_bundle_.overlap_orb_beta),
                     this->pv,
                     adjs_all,
                     total_coeffs,
                     vnl_total);
        write_matrix_csr(ucell,
                         this->pv,
                         vnl_total,
                         "vnl_totalrs1_nao.csr",
                         "VNL_TOTAL",
                         "total nonlocal matrix");

        hamilt::HContainer<Complex> vnl_scalar(hso);
        const std::vector<ProjectorCoeffTable> scalar_coeffs = build_coeff_tables(ucell, NonlocalCoeffMode::Scalar);
        assemble_hso(ucell,
                     *(two_center_bundle_.overlap_orb_beta),
                     this->pv,
                     adjs_all,
                     scalar_coeffs,
                     vnl_scalar);
        write_matrix_csr(ucell,
                         this->pv,
                         vnl_scalar,
                         "vnl_scalarrs1_nao.csr",
                         "VNL_SCALAR",
                         "scalar nonlocal matrix");
    }
    write_soc_meta(write_debug_matrices);

    ModuleBase::timer::end("ESolver_GetHSO", "runner");
}

void ESolver_GetHSO::after_all_runners(UnitCell& ucell) {}

double ESolver_GetHSO::cal_energy()
{
    return 0.0;
}

void ESolver_GetHSO::cal_force(UnitCell& ucell, ModuleBase::matrix& force) {}

void ESolver_GetHSO::cal_stress(UnitCell& ucell, ModuleBase::matrix& stress) {}

} // namespace ModuleESolver
