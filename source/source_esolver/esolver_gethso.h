#ifndef ESOLVER_GETHSO_H
#define ESOLVER_GETHSO_H

#include "source_basis/module_nao/two_center_bundle.h"
#include "source_cell/unitcell.h"
#include "source_esolver/esolver_ks.h"

namespace ModuleESolver
{

class ESolver_GetHSO : public ESolver_KS
{
  public:
    ESolver_GetHSO();
    ~ESolver_GetHSO();

    void before_all_runners(UnitCell& ucell, const Input_para& inp) override;
    void after_all_runners(UnitCell& ucell) override;
    void runner(UnitCell& ucell, const int istep) override;

    double cal_energy() override;
    void cal_force(UnitCell& ucell, ModuleBase::matrix& force) override;
    void cal_stress(UnitCell& ucell, ModuleBase::matrix& stress) override;

  protected:
    Parallel_Orbitals pv;
    TwoCenterBundle two_center_bundle_;
    LCAO_Orbitals orb_;
};

} // namespace ModuleESolver

#endif
