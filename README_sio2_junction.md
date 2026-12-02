# Periodic silica chemical junctions

The Python API in nnpgen.geo.sio2_junction combines two commensurate,
differently functionalized silica slabs on a single reference Si/bridging-O
backbone. It supports x- or y-directed lateral joins and whole CH3/OH pendant
groups. It does not cut the network into open surfaces or add seam bonds by
distance heuristics.

## Construction

1. Register donor Si atoms to reference Si atoms by a periodic translation
   and bijective assignment. Reject incompatible lateral cells or excessive
   residuals.
2. Compare bridging Si-O-Si graphs after assignment; reject nonisomorphic
   networks.
3. Extract intact pendant groups. Each fragment must have exactly one parent
   Si and a CH3 or OH composition.
4. Fit a proper rotation using the two corresponding bridging-O directions
   around the parent Si. Preserve the entire fragment and its internal
   distances.
5. Create the orthogonal periodic reference backbone, wrap that backbone,
   then attach donor fragments to the corresponding parent Si atoms.
6. Translate the second decorated patch by one lateral patch vector. Wrap
   only in the final doubled cell.

Wrapping each decorated half before assembly can detach a ligand that extends
across the patch boundary. Assignment therefore follows the parent Si, not
an atom's side of a coordinate cutoff.

    from ase.io import read, write
    from nnpgen.geo.sio2_junction import build_junction

    reference = read("reference.xyz", index=0)
    donor_a = read("surface_a.xyz", index=0)
    donor_b = read("surface_b.xyz", index=0)
    slab, audit = build_junction(reference, donor_a, donor_b, axis="x",
                                 repeat_a=5, repeat_b=3)
    write("junction.xyz", slab, format="extxyz")

The intended primitive lateral lattice is hexagonal with a 120-degree angle.
The orthogonal patch vectors are repeat_a*a and repeat_b*(a+2*b).
The solvent builder must use the resulting slab directly, without repeating it
again or applying the hexagonal-to-orthogonal transform a second time.

## Validation and limits

The geometry audit checks Si, O, C and H covalent coordination, short contacts,
and Si-O connections at both the internal chemical boundary and the outer
periodic boundary. Bond cutoffs are explicitly defined in the module. Atom
arrays record the chemical domain, reference identity and intact fragment
ownership.

Geometry acceptance does not establish an energy minimum, force-field
coverage, contact angle, wettability ranking or sliding/detachment behaviour.
Using a shared reference backbone intentionally changes the donors' relaxed
core coordinates. These are unrelaxed model candidates and require separate
energetic qualification and equilibration.

Two lateral domains under periodic boundary conditions form a periodic AB
stripe with two chemical steps. They are not a monotonic gradient extending
indefinitely. An atomically abrupt coverage step is not a smooth chemical
gradient.

Doubling water count while retaining a single bubble does not preserve the
original nominal liquid density. For a single-box fill volume V and bubble
volume B, density preservation would require
N_new = N_old * (2*V - B)/(V - B). Count-preserving and density-preserving
choices must be recorded explicitly.

## Regression checks

Run the standard-library test entry point in the existing ASE/SciPy runtime:

    PYTHONPATH=src python tests/test_geo_sio2_junction.py

It checks rigid rotations, rejection of degenerate local frames, Si
reordering/translation, x/y boundary-crossing ligand ownership, periodic bond
detection, incompatible backbone rejection, and the four existing nanobubble
builder checks. It does not require installing a new test dependency.
