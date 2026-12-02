"""Junction regression checks, runnable without extra test dependencies."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from nnpgen.geo.sio2_junction import (
    align_si, bonds, join_patches, prepare_donor, proper_rotation,
)

class JunctionTests(unittest.TestCase):
    def test_rigid_proper_rotation(self):
        theta=0.37
        target=np.array([[np.cos(theta),-np.sin(theta),0],
                         [np.sin(theta),np.cos(theta),0],[0,0,1.]])
        vectors=np.array([[1.,0,0],[0,1.,0]])
        fitted=proper_rotation(vectors.copy(),vectors@target)
        self.assertAlmostEqual(np.linalg.det(fitted),1.)
        fragment=np.array([[0.,0,1.8],[0.4,0.7,2.2]])
        self.assertAlmostEqual(np.linalg.norm(fragment[1]-fragment[0]),
            np.linalg.norm((fragment@fitted)[1]-(fragment@fitted)[0]))
        np.testing.assert_allclose(vectors@fitted,vectors@target,atol=1e-12)

    def test_collinear_frame_rejected(self):
        with self.assertRaisesRegex(ValueError,"non-collinear"):
            proper_rotation(np.array([[1.,0,0],[2.,0,0]]),
                            np.array([[0.,1,0],[0.,2,0]]))

    def test_si_mapping_reordering_and_translation(self):
        reference=Atoms("Si3",positions=[[2.,2,3],[6.,3,4],[4.,7,5]],
                        cell=[15,15,20],pbc=[1,1,0])
        donor=reference[[2,0,1]]
        donor.positions += [0.6,-0.8,1.2]
        mapping,metadata=align_si(reference,donor)
        self.assertEqual(mapping,{0:2,1:0,2:1})
        self.assertLess(metadata["si_max_residual_A"],1e-10)

    def _whole_ligand(self,axis,k):
        positions=np.array([[5.,5.,5.],[5.,5.,5.]])
        positions[:,k]=[9.2,10.8]
        patch=Atoms("SiC",positions=positions,cell=[10,10,20],pbc=[1,1,0])
        joined=join_patches(patch,patch,axis=axis)
        distance=find_mic(joined.positions[1]-joined.positions[0],joined.cell,joined.pbc)[1]
        self.assertAlmostEqual(distance,1.6)
        self.assertEqual(joined.arrays["domain"].tolist(),[0,0,1,1])
        self.assertGreater(joined.positions[1,k],10.)
        self.assertAlmostEqual(joined.cell[k,k],20.)

    def test_whole_ligand_crossing_x_patch(self):
        self._whole_ligand("x",0)

    def test_whole_ligand_crossing_y_patch(self):
        self._whole_ligand("y",1)

    def test_periodic_bond_detected(self):
        atoms=Atoms("SiO",positions=[[0.3,2,2],[8.7,2,2]],
                    cell=[10.,10.,20.],pbc=[1,1,0])
        i,j,d,s=bonds(atoms)
        self.assertEqual(len(i),2)
        np.testing.assert_allclose(d,1.6)
        self.assertTrue(np.any(s[:,0] != 0))

    def test_different_backbone_rejected(self):
        reference=Atoms("Si3O2",positions=[[1,5,5],[4,5,5],[7,5,5],
                            [2.5,5,5],[5.5,5,5]],cell=[15,15,20],pbc=[1,1,0])
        with self.assertRaisesRegex(ValueError,"graphs differ"):
            prepare_donor(reference,reference[:4])

class ExistingNanobubbleTests(unittest.TestCase):
    """Run the four existing standalone assertions without installing pytest."""
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).with_name("test_geo_sio2_nanobubble.py")
        spec=importlib.util.spec_from_file_location("base_nanobubble_tests",path)
        cls.module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_existing_small_build(self):
        with tempfile.TemporaryDirectory(prefix="nnpgen-junction-test-") as tmp:
            self.module.test_sio2_nanobubble_small_build(Path(tmp))

    def test_existing_cell_roundoff(self):
        with tempfile.TemporaryDirectory(prefix="nnpgen-junction-test-") as tmp:
            self.module.test_orthorhombic_hex120_snaps_roundoff(Path(tmp))

    def test_existing_sphere_geometry(self):
        self.module.test_sphere_bubble_geometry_uses_surface_gap_as_bottom_clearance()

    def test_existing_independent_bubble_gap(self):
        self.module.test_sphere_bubble_bottom_gap_can_be_decoupled_from_solution_gap()

if __name__=="__main__":
    unittest.main()
