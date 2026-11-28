"""Resolve ray-casting disagreements with a full-mesh winding-number check."""
import numpy as np
import audit_lumen_containment as V
from recheck_validation_containment import winding

def guarded_classification(original,evidence):
    def classify(surface,mask,image,s,points,zone,has_contact):
        try:
            return original(surface,mask,image,s,points,zone,has_contact)
        except AssertionError as error:
            if str(error)!='Ray directions disagree away from surface':raise
        voxel,sdf=V.A.signed_membership(mask,image,points)
        rays=surface.contains(points);agree=(rays==rays[:,:1]).all(1)
        w=winding(surface.tri,points)
        # Acceptance criteria of the full-mesh containment check.
        if not np.allclose(abs(w),1.,atol=1e-6,rtol=0) or not voxel.all():
            raise ValueError('Full-mesh containment audit failed; review lumen geometry')
        if (agree&~rays[:,0]).any():raise ValueError('Agreed exterior ray samples require review')
        evidence.update(full_mesh_fallback_used=True,samples=len(points),
            original_ray_disagreement_samples=int((~agree).sum()),max_winding_error=float(np.max(abs(abs(w)-1))),
            voxel_outside=0,winding_outside=0,measurement_definition_changed=False)
        counts={}
        for name,region in V.regions(s,zone,has_contact).items():
            counts.update({f'{name}_samples':int(region.sum()),f'{name}_outside_mesh':0,
                f'{name}_outside_voxel':0,f'{name}_outside_sdf':int((region&(sdf>0)).sum()),f'{name}_max_outside_mm':0.})
        return counts,dict(voxel_inside=voxel,mesh_outside=np.zeros(len(s),bool))
    return classify
