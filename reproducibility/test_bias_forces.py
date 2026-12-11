"""T08 executable numerical checks using actual OpenMM Reference contexts."""
from pathlib import Path
import sys
import unittest
import numpy as np
import openmm
from openmm import unit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mg_bias_forces import BiasBundle,CNRestraint,TERMS,PREFIX,pseudo_huber,smooth_ramp,validate_force_box
from mg_coordination import minimum_image,radial_switch
from test_coordination import fixture


def diagnostic_specs():
    """Numerical test fixture only: deliberately not a production prescription."""
    return {name:CNRestraint(target,2.,1.,r0,n) for name,target,r0,n in [
        ('water',4.,3.5,6),('beta',1.,2.6,16),('alpha',0.,2.6,16),('ser17',1.,2.6,16),('thr35',0.,2.6,16)]}


def build_system(registry,box_A,background=True):
    s=openmm.System()
    for a in registry.atoms:s.addParticle(a.get('mass_Da',24.305 if a['element'].upper()=='MG' else 16.))
    s.setDefaultPeriodicBoxVectors(*[openmm.Vec3(*r/10)*unit.nanometer for r in box_A])
    if background:
        f=openmm.CustomExternalForce('0.5*k*(x*x+y*y+z*z)');f.addGlobalParameter('test_background_k',.03)
        # This force is intentionally nonperiodic; wrapping tests use ONLY bias group.
        f.setEnergyFunction('0.5*test_background_k*(x*x+y*y+z*z)')
        f.setForceGroup(3)  # Regression: a background Hamiltonian need not be in group 0.
        for i in range(len(registry.atoms)):f.addParticle(i,[])
        s.addForce(f)
    return s


def install(system,reg,slots=3):
    return BiasBundle(system,reg,diagnostic_specs(),hill_slots=slots,pi_wall_A=8.,
                      pi_wall_k_kJ_mol_nm2=10.,pi_wall_cap_kJ_mol_nm=2.,hill_force_cap_kJ_mol_nm=100.)


def state_values(state):
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))


def numpy_energy(bundle,positions_A,scales,master=1.):
    """Independent energy calculation using T07 geometry and NumPy, in kJ/mol."""
    p=np.asarray(positions_A);mg=bundle.registry.mg_index;box=bundle.box*10;e=0.
    for name,ids in bundle.indices.items():
        d=np.linalg.norm(minimum_image(p[list(ids)]-p[mg],box),axis=1)
        s=bundle.specs[name];cn=radial_switch(d,s.r0_A,s.power)[0].sum()
        e+=scales.get(name,0.)*pseudo_huber(cn-s.target,s.k_kJ_mol,s.slope_cap_kJ_mol/s.k_kJ_mol)[0]
    r=np.linalg.norm(minimum_image(p[bundle.registry.pi_p_index]-p[mg],box))/10
    e+=scales.get('wall',0.)*pseudo_huber(max(0,bundle.wall_A/10-r),bundle.wall_k,bundle.wall_cap/bundle.wall_k)[0]
    for name,pair in bundle.pairs.items():
        r=np.linalg.norm(minimum_image(p[pair[1]]-p[pair[0]],box))/10
        for amp,mu,sigma in bundle.hill_records[name]:e+=amp*np.exp(-.5*((r-mu)/sigma)**2)
    return float(master*e)


class BiasForceChecks(unittest.TestCase):
    def setUp(self):
        self.reg,self.p,self.box,self.config,self.adj,self.ix=fixture()
        self.system=build_system(self.reg,self.box);self.bundle=install(self.system,self.reg)
        self.integrator=openmm.VerletIntegrator(.0001*unit.picosecond)
        self.context=openmm.Context(self.system,self.integrator,openmm.Platform.getPlatformByName('Reference'))
        self.context.setPositions(self.p/10)
    def tearDown(self):
        del self.context;del self.integrator
    def values(self):return state_values(self.bundle.bias_state(self.context))
    def enable(self):
        scales={n:.7 for n in (*TERMS,'wall')};self.bundle.set_scales(self.context,**scales)
        self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=.2,center_A=10.,sigma_A=.8,activation_fraction=1.)
        return scales

    def test_zero_action_defaults_and_capacity(self):
        e,f=self.values();self.assertEqual(e,0);np.testing.assert_array_equal(f,0)
        self.assertIsNone(self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=0.,center_A=10.,sigma_A=.8))
        self.assertEqual(self.bundle.used['pi'],0)
        for i in range(3):self.assertEqual(self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=.1,center_A=10.,sigma_A=.8),i)
        with self.assertRaises(RuntimeError):self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=.1,center_A=10.,sigma_A=.8)

    def test_units_independent_energy_and_force_differences(self):
        scales=self.enable();e,f=self.values();self.assertAlmostEqual(e,numpy_energy(self.bundle,self.p,scales),places=11)
        q=self.p/10;h=1e-5
        for i in range(len(q)):
            for axis in range(3):
                v=q.copy();v[i,axis]+=h;self.context.setPositions(v);ep=self.values()[0]
                v[i,axis]-=2*h;self.context.setPositions(v);em=self.values()[0]
                self.assertAlmostEqual(f[i,axis],-(ep-em)/(2*h),delta=2e-5)
        self.context.setPositions(q)
        np.testing.assert_allclose(f.sum(axis=0),0,atol=1e-11)

    def test_gaussian_direction_and_kcal_conversion(self):
        mg,pi=self.bundle.pairs['pi'];self.p[pi]=self.p[mg]+[10.8,0,0];self.context.setPositions(self.p/10)
        self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=1.,center_A=10.,sigma_A=.8,activation_fraction=1.)
        e,f=self.values();self.assertAlmostEqual(e,4.184*np.exp(-.5),places=11)
        self.assertGreater(f[pi,0],0);np.testing.assert_allclose(f[pi],-f[mg],atol=1e-12)
        self.assertAlmostEqual(f[pi,0],4.184/.08*np.exp(-.5),places=9)

    def test_coordination_force_directions_and_identity_exchange(self):
        self.bundle.set_scales(self.context,water=1.)
        e,f=self.values()
        for i in self.ix['waters']:self.assertLess(np.dot(f[i],self.p[i]-self.p[0]),0)
        self.bundle.set_scales(self.context,water=0.,alpha=1.)
        i=self.ix['alpha'];self.p[i]=self.p[0]+[2.5,0,0];self.context.setPositions(self.p/10)
        self.assertGreater(self.values()[1][i,0],0)
        self.bundle.set_scales(self.context,alpha=0.,beta=1.)
        before=self.values()[0];a,b=self.ix['beta'][:2];self.p[[a,b]]=self.p[[b,a]];self.context.setPositions(self.p/10)
        self.assertAlmostEqual(before,self.values()[0],places=12)

    def test_periodic_independent_wrapping(self):
        self.enable();e,f=self.values();rng=np.random.default_rng(7)
        shifted=self.p+rng.integers(-4,5,size=self.p.shape)@self.box+np.array([29.,-13.,6.])
        self.context.setPositions(shifted/10);ee,ff=self.values()
        self.assertAlmostEqual(e,ee,places=10);np.testing.assert_allclose(f,ff,atol=1e-9)

    def test_complete_removal_background_and_no_resurrection(self):
        before=state_values(self.context.getState(getEnergy=True,getForces=True,groups=self.bundle.background_group_mask))
        self.enable();self.bundle.add_hill(self.context,'fixed_O3B',amplitude_kcal_mol=.2,center_A=10.,sigma_A=.8,activation_fraction=1.)
        self.bundle.remove_all(self.context);self.bundle.resume_empty(self.context)
        e,f=self.values();self.assertEqual(e,0.);np.testing.assert_array_equal(f,0.)
        after=state_values(self.context.getState(getEnergy=True,getForces=True))
        self.assertEqual(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1])
        self.assertTrue(all(v==0 for v in self.bundle.used.values()))
        self.assertEqual(self.bundle.background_group_mask,1<<3)

    def test_wall_continuity_and_force_bound(self):
        self.bundle.set_scales(self.context,wall=1.);pi=self.reg.pi_p_index
        for r in [1.,4.,7.99999,8.,8.00001,12.]:
            self.p[pi]=self.p[0]+[r,0,0];self.context.setPositions(self.p/10);e,f=self.values()
            self.assertGreaterEqual(f[pi,0],-1e-12);self.assertLessEqual(f[pi,0],2.+1e-12)
            if r>=8.:self.assertAlmostEqual(e,0.,places=12)
            if abs(r-8.)<.001:self.assertLess(abs(f[pi,0]),1e-4)

    def test_smooth_ramp_and_scale_validation(self):
        self.assertEqual(smooth_ramp(-1,0,2,0,1),0);self.assertEqual(smooth_ramp(3,0,2,0,1),1)
        self.assertAlmostEqual(smooth_ramp(1,0,2,0,1),.5)
        self.assertLess(smooth_ramp(1e-5,0,2,0,1)/1e-5,1e-4)
        with self.assertRaises(ValueError):self.bundle.set_scales(self.context,water=1.1)
        with self.assertRaises(ValueError):validate_force_box(np.array([[6.,0,0],[1,6,0],[0,0,6]]))
        before=self.context.getParameter(PREFIX+'s_water')
        with self.assertRaises(ValueError):self.bundle.set_scales(self.context,water=.5,unknown=.5)
        self.assertEqual(before,self.context.getParameter(PREFIX+'s_water'))

    def test_new_hill_starts_off_and_can_ramp_with_force_bound(self):
        slot=self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=.2,center_A=10.,sigma_A=.8)
        self.assertEqual(self.values()[0],0.)
        for t in [0.,.25,.5,.75,1.]:
            fraction=smooth_ramp(t,0,1,0,1);self.bundle.set_hill_fraction(self.context,'pi',slot,fraction)
            self.assertAlmostEqual(self.values()[0],numpy_energy(self.bundle,self.p,{}),places=12)
        with self.assertRaises(ValueError):self.bundle.add_hill(self.context,'pi',amplitude_kcal_mol=1.,center_A=10.,sigma_A=.001)

    def test_short_fixed_hamiltonian_energy_stability(self):
        self.enable();self.context.setVelocities(np.zeros_like(self.p))
        before=self.context.getState(getEnergy=True);e0=before.getPotentialEnergy()+before.getKineticEnergy()
        self.integrator.step(100)
        after=self.context.getState(getEnergy=True,getPositions=True);e1=after.getPotentialEnergy()+after.getKineticEnergy()
        self.assertLess(abs((e1-e0).value_in_unit(unit.kilojoule_per_mole)),1e-5)
        self.assertTrue(np.isfinite(after.getPositions(asNumpy=True).value_in_unit(unit.nanometer)).all())


if __name__=='__main__':unittest.main()
