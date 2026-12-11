"""Evidence checks for T02; no molecular dynamics or Context creation."""
import copy
from types import SimpleNamespace
import unittest
import numpy as np
from common import ROOT,functions_from_source
from model_specification import raw_psf,phosphate_roles,legacy_propagated_steps


class ModelSpecificationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atoms,cls.adjacent=raw_psf(ROOT/'src/step3_input.psf')

    def test_real_topology_phosphate_species(self):
        pi=[a for a in self.atoms if a['residue']=='H2PO4']
        self.assertEqual(len(pi),7)
        self.assertAlmostEqual(sum(a['charge_e'] for a in pi),-1)
        protons=[a for a in pi if a['mass_Da']<2]
        self.assertEqual({a['atom'] for a in protons},{'H1','H2'})
        self.assertEqual({self.atoms[j]['atom'] for a in protons for j in self.adjacent[a['index0']]},{'O1','O4'})

    def test_terminal_candidates_and_bridge_from_connectivity(self):
        roles=phosphate_roles(self.atoms,self.adjacent)
        self.assertEqual({self.atoms[i]['atom'] for i,r in roles.items() if r=='terminal_beta_candidate'},{'O1B','O2B','O3B'})
        self.assertEqual(roles[7835],'alpha_beta_bridge')
        # Labels alone must not determine role: an O3B also bonded to PA becomes bridging.
        adjacent=copy.deepcopy(self.adjacent);adjacent[7839].add(7832)
        self.assertEqual(phosphate_roles(self.atoms,adjacent)[7839],'alpha_beta_bridge')

    def test_reported_step_defect_matches_actual_legacy_function(self):
        ns=functions_from_source(ROOT/'src/env_protein.py',['_propagate'])
        ns['unit']=SimpleNamespace(nanometer=object())
        class Array:
            def value_in_unit(self,_):return np.array([[0.,0.,0.],[1.,0.,0.]])
        state=SimpleNamespace(getPositions=lambda **kw:Array(),getVelocities=lambda **kw:Array())
        for requested,freq in [(1000,40),(5000,40),(1001,40),(20,40),(0,40)]:
            calls=[]
            sim=SimpleNamespace(integrator=SimpleNamespace(step=calls.append),context=SimpleNamespace(getState=lambda **kw:state))
            ns['_propagate'](sim,requested,freq,0,1)
            self.assertEqual(sum(calls),legacy_propagated_steps(requested,freq))
        self.assertNotEqual(legacy_propagated_steps(1001,40),1001)
        self.assertEqual(legacy_propagated_steps(0,40),40)

    def test_openmm_unit_conversion_and_bias_periodicity(self):
        import importlib.util
        from openmm import unit
        spec=importlib.util.spec_from_file_location('model_test_env',ROOT/'src/env_protein.py')
        env=importlib.util.module_from_spec(spec);spec.loader.exec_module(env)
        self.assertEqual(env.FRIC.value_in_unit(unit.picosecond**-1),1.)
        self.assertFalse(env.ProteinEnv._make_slot_force(0,1,1).usesPeriodicBoundaryConditions())


if __name__=='__main__':unittest.main()
