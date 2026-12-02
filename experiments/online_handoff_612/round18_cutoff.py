"""Canonicalize duplicate exact-cutoff receipts without changing any native clock evidence."""
import copy
from round11_dual_clock import registered_cutoff as original

def registered_cutoff(clock,duration_s=60.):
 record=clock;normalized=False;bracket=clock.get('cutoff_bracket')
 if bracket and len(bracket)==2:
  left,right=bracket;end=int(clock['arm_clock_ns'])+round(duration_s*1e9)
  if left[0]==end==right[0] and right[1]<left[1]:
   record=copy.deepcopy(clock);record['cutoff_bracket']=[right,left];normalized=True
 result=original(record,duration_s)
 if result is not None:result.update(equal_ros_plateau_order_normalized=normalized,native_clock_receipt_unchanged=True)
 return result
