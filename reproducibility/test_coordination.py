"""T07 physical invariants and counterexamples; no molecular dynamics."""
import copy
from itertools import product
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mg_coordination import (make_registry,measure_frame,measure_openmm_state,minimum_image,
    radial_switch,octahedral_angles,validate_cell)


def fixture():
    cfg=json.loads((Path(__file__).parent/'coordination_v1.json').read_text());atoms=[];pos=[]
    def atom(seg,resid,rn,name,el,delta):
        atoms.append(dict(segment=seg,resid=str(resid),residue=rn,atom=name,element=el,atom_type=el,charge_e=0.))
        pos.append(np.asarray(delta)+30)
        return len(atoms)-1
    mg=atom('HETA',168,'MG','MG','MG',[0,0,0]);pi=atom('HETC',169,'H2PO4','P','P',[12,0,0])
    pa=atom('HETB',167,'GDP','PA','P',[10,10,0]);pb=atom('HETB',167,'GDP','PB','P',[10,8,0])
    beta=[atom('HETB',167,'GDP',name,'O',[2.1,0,0] if j==0 else [10,6+j,0]) for j,name in enumerate(['O1B','O2B','O3B'])]
    alpha=atom('HETB',167,'GDP','O1A','O',[10,10,1]);bridge=atom('HETB',167,'GDP','O3A','O',[10,9,0])
    ser=atom('PROA',17,'SER','OG','O',[-2.1,0,0]);thr=atom('PROA',35,'THR','OG1','O',[-10,0,0])
    waters=[atom('SOLV',i+1,'TIP3','OH2','O',d) for i,d in enumerate([[0,2.1,0],[0,-2.1,0],[0,0,2.1],[0,0,-2.1]])]
    other=atom('PROB',1,'ASN','ND2','N',[10,-10,0]);pi_o=atom('HETC',169,'H2PO4','O2','O',[11,0,0])
    adj=[set() for _ in atoms]
    for i,j in [(b,pb) for b in beta]+[(alpha,pa),(bridge,pa),(bridge,pb),(pi_o,pi)]:adj[i].add(j);adj[j].add(i)
    reg=make_registry(atoms,adj,cfg['selection'])
    return reg,np.array(pos,float),np.eye(3)*60,cfg,adj,dict(beta=beta,alpha=alpha,bridge=bridge,ser=ser,thr=thr,waters=waters,other=other,pi=pi)


class CoordinationChecks(unittest.TestCase):
    def setUp(self):self.reg,self.p,self.box,self.cfg,self.adj,self.ix=fixture()
    def score(self):return measure_frame(self.p,self.box,self.reg,self.cfg,self.reg.keys)

    def test_ideal_composition_not_validated_product(self):
        r=self.score();self.assertTrue(r['candidate_composition_match']);self.assertIsNone(r['canonical_product_gate'])
        self.assertEqual(r['total_hard_donors'],6);self.assertEqual(r['hard_donor_counts']['water'],4)
        self.assertAlmostEqual(r['octahedral_angle_diagnostic']['rms_angle_deviation_deg'],0.)

    def test_alpha_bridge_and_unexpected_donors_not_missed(self):
        for label,group in [('alpha','gdp_alpha_terminal'),('bridge','gdp_alpha_beta_bridge'),('other','unexpected')]:
            with self.subTest(label=label):
                i=self.ix[label];old=self.p[i].copy();self.p[i]=self.p[0]+[1.8,1.,0]
                r=self.score();self.assertEqual(r['hard_donor_counts'][group],1);self.assertFalse(r['candidate_composition_match']);self.p[i]=old

    def test_beta_identity_exchange(self):
        a,b=self.ix['beta'][:2];self.p[[a,b]]=self.p[[b,a]]
        r=self.score();self.assertTrue(r['candidate_composition_match'])
        self.assertIn(self.reg.keys[b],r['hard_donor_keys'])

    def test_two_partial_contacts_do_not_count_as_one(self):
        a,b=self.ix['beta'][:2];self.p[a]=self.p[0]+[2.6,0,0];self.p[b]=self.p[0]+[0,2.6,0]
        r=self.score();self.assertAlmostEqual(r['smooth_coordination']['gdp_beta_terminal'],1.,places=8)
        self.assertEqual(r['hard_donor_counts']['gdp_beta_terminal'],2);self.assertFalse(r['candidate_composition_match'])
        self.p[a]=self.p[0]+[2.6+1e-8,0,0]
        self.assertEqual(self.score()['hard_donor_counts']['gdp_beta_terminal'],1)

    def test_broad_switch_does_not_replace_four_hard_waters(self):
        for j,i in enumerate(self.ix['waters']):self.p[i]=self.p[0]+np.array([[3,0,0],[-3,0,0],[0,3,0],[0,-3,0]])[j]
        self.cfg['switch_r0_A']=5.;r=self.score()
        self.assertGreater(r['smooth_coordination']['water'],3.9);self.assertEqual(r['hard_donor_counts']['water'],0)
        self.assertFalse(r['candidate_composition_match'])

    def test_zero_one_many_donors(self):
        self.p[1:]=self.p[0]+[10,10,10]
        r=self.score();self.assertEqual(r['total_hard_donors'],0);self.assertFalse(r['octahedral_angle_diagnostic']['available'])
        self.p[self.ix['ser']]=self.p[0]+[2.1,0,0];self.assertEqual(self.score()['total_hard_donors'],1)

    def test_atom_reorder_and_registry_reorder(self):
        rng=np.random.default_rng(50);order=rng.permutation(len(self.p));keys=[self.reg.keys[i] for i in order]
        r=measure_frame(self.p[order],self.box,self.reg,self.cfg,keys)
        self.assertEqual(r['hard_donor_counts'],self.score()['hard_donor_counts'])
        reverse={int(old):new for new,old in enumerate(order)}
        reg=make_registry([self.reg.atoms[i] for i in order],[{reverse[j] for j in self.adj[i]} for i in order],self.cfg['selection'])
        self.assertEqual(reg.fingerprint,self.reg.fingerprint)
        q=measure_frame(self.p[order],self.box,reg,self.cfg,reg.keys)
        self.assertEqual(q['hard_donor_counts'],r['hard_donor_counts'])
        with self.assertRaises(ValueError):measure_frame(self.p,self.box,self.reg,self.cfg,[keys[0]]*len(keys))

    def test_independent_wrapping_and_global_translation(self):
        before=self.score();rng=np.random.default_rng(9)
        self.p+=rng.integers(-3,4,size=self.p.shape)@self.box+np.array([24.8,-33,17])
        after=self.score();self.assertEqual(before['hard_donor_counts'],after['hard_donor_counts'])
        for g in before['smooth_coordination']:self.assertAlmostEqual(before['smooth_coordination'][g],after['smooth_coordination'][g],places=10)

    def test_skew_nearest_image_against_exhaustive_search(self):
        b=np.array([[10.,0,0],[9.,2,0],[0,0,10.]])
        rng=np.random.default_rng(20);d=rng.uniform(-.5,.5,(30,3))@b
        shifts=np.array(list(product(range(-7,8),repeat=3)))@b
        exact=np.min(np.linalg.norm(d[:,None,:]-shifts[None,:,:],axis=2),axis=1)
        actual=minimum_image(d,b)
        np.testing.assert_allclose(np.linalg.norm(actual,axis=1),exact,atol=1e-11)
        special=np.array([.49,.49,0])@b
        self.assertLess(np.linalg.norm(minimum_image(special,b)),np.linalg.norm(special)/4)
        wrapped=d+np.array([3,-4,2])@b
        np.testing.assert_allclose(minimum_image(wrapped,b),actual,atol=1e-11)

    def test_invalid_cells_and_missing_geometry_rejected(self):
        for b in [np.zeros((3,3)),np.diag([2,2,-2]),np.full((3,3),np.nan)]:
            with self.assertRaises(ValueError):validate_cell(b)
        with self.assertRaises(ValueError):measure_frame(self.p,np.eye(3)*4,self.reg,self.cfg,self.reg.keys)
        self.cfg['calibration_status']='validated'
        with self.assertRaises(ValueError):self.score()

    def test_radial_derivative_zero_midpoint_and_finite_difference(self):
        s,d=radial_switch(np.array([0.,2.6,1e100]));np.testing.assert_allclose(s,[1.,.5,0.]);self.assertEqual(d[0],0)
        self.assertAlmostEqual(d[1],-16/(4*2.6))
        x=np.array([1.9,2.3,2.6,3.,4.]);eps=1e-6
        numerical=(radial_switch(x+eps)[0]-radial_switch(x-eps)[0])/(2*eps)
        np.testing.assert_allclose(radial_switch(x)[1],numerical,atol=1e-9,rtol=1e-7)

    def test_geometry_rotation_and_distortion(self):
        v=np.vstack([np.eye(3),-np.eye(3)])*2.1
        q,_=np.linalg.qr(np.random.default_rng(30).normal(size=(3,3)))
        self.assertAlmostEqual(octahedral_angles(v@q)['rms_angle_deviation_deg'],0.,places=6)
        v[0]=[2.1,1.1,0];self.assertGreater(octahedral_angles(v)['rms_angle_deviation_deg'],3.)

    def test_openmm_state_unit_adapter_matches_array_path(self):
        from openmm import unit
        owner=self
        class State:
            def getPositions(self,**kwargs):return unit.Quantity(owner.p/10,unit.nanometer)
            def getPeriodicBoxVectors(self,**kwargs):return unit.Quantity(owner.box/10,unit.nanometer)
        a=measure_openmm_state(State(),self.reg,self.cfg,self.reg.keys);b=self.score()
        self.assertEqual(a['hard_donor_counts'],b['hard_donor_counts'])
        self.assertAlmostEqual(a['MgP_A'],b['MgP_A'],places=12)

    def test_missing_PDB_element_uses_topology_but_conflicts_fail(self):
        from validate_coordination import check_pdb_element
        self.assertTrue(check_pdb_element('', 'P', 'K'))
        self.assertFalse(check_pdb_element('K', 'K', 'K'))
        with self.assertRaises(ValueError):check_pdb_element('P','P','K')


if __name__=='__main__':unittest.main()
