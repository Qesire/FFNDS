"""Read-only prototype for holding UniPC's converted model output m=z-sigma*v.

No native queries, scheduler updates, or current teacher input are accepted by
the predictor. Sigma is the exact FP32 solver value promoted to the requested
arithmetic dtype, never the truncated model timestep divided by 1000.
"""
from __future__ import annotations

import numpy as np


def _sigma(sigma, dtype, minimum_sigma=0.0):
    value=float(sigma)
    if not np.isfinite(value) or value <= minimum_sigma or minimum_sigma < 0:
        raise ValueError('sigma must exceed the explicitly configured nonnegative minimum')
    return np.asarray(value,dtype=dtype)


def encode_model_output(model_input, guided_flow, sigma, dtype=np.float32):
    """The pre-UniC converted model output; do not substitute last_sample."""
    z,v=np.asarray(model_input,dtype=dtype),np.asarray(guided_flow,dtype=dtype)
    if z.shape != v.shape: raise ValueError('input and guided flow shapes differ')
    sig=_sigma(sigma,dtype)
    return np.subtract(z,np.multiply(sig,v,dtype=dtype),dtype=dtype)


def predict_m_hold(anchor_input, anchor_flow, anchor_sigma, current_input,
                   current_sigma, *, dtype=np.float32, minimum_sigma=0.0):
    """Hold the last same-expert native m and reconstruct current guided flow.

    float32 defines a CPU production-arithmetic prototype, not CUDA bitwise
    equivalence. float64 gives the mathematical coordinate reference. The
    caller retains the frozen native schedule, including its final native
    calls; no model prediction is defined at the terminal sigma=0.
    """
    sig=_sigma(current_sigma,dtype,minimum_sigma)
    anchor_m=encode_model_output(anchor_input,anchor_flow,anchor_sigma,dtype)
    current=np.asarray(current_input,dtype=dtype)
    if current.shape != anchor_m.shape: raise ValueError('current input shape differs')
    prediction=np.divide(np.subtract(current,anchor_m,dtype=dtype),sig,dtype=dtype)
    if not np.isfinite(prediction).all(): raise ValueError('nonfinite coordinate prediction')
    return prediction,anchor_m


def transport_increment(anchor_input, anchor_flow, anchor_sigma, current_input,current_sigma):
    """Real-arithmetic form of m-hold minus flow-hold, no teacher involved."""
    sig=float(_sigma(current_sigma,np.float64))
    za,va,z=(np.asarray(v,dtype=np.float64) for v in (anchor_input,anchor_flow,current_input))
    return (z-za+(float(anchor_sigma)-sig)*va)/sig


def score_coordinate_window(anchor_input,anchor_flow,anchor_sigma,current_input,current_sigma,
                            teacher,*,response=None,historical_y=None):
    """Teacher is consumed only after both predictions have been formed."""
    from response_geometry import diagnose_increment,diagnose_response
    pred32,m32=predict_m_hold(anchor_input,anchor_flow,anchor_sigma,current_input,current_sigma,dtype=np.float32)
    pred64,m64=predict_m_hold(anchor_input,anchor_flow,anchor_sigma,current_input,current_sigma,dtype=np.float64)
    z=np.asarray(current_input,dtype=np.float64).reshape(-1)
    truth=np.asarray(teacher,dtype=np.float64).reshape(-1)
    hold=np.asarray(anchor_flow,dtype=np.float64).reshape(-1)
    p32,p64=pred32.reshape(-1).astype(np.float64),pred64.reshape(-1)
    if truth.shape != hold.shape: raise ValueError('teacher shape differs')
    sig=float(current_sigma)
    native_m64=z-sig*truth
    native_m32=encode_model_output(current_input,teacher,current_sigma,np.float32).reshape(-1)
    realized_m32=encode_model_output(current_input,pred32,current_sigma,np.float32).reshape(-1)
    teacher_sq=float(truth@truth)
    denominator=max(np.sqrt(teacher_sq),1e-12)
    residual=truth-hold
    delta=p32-hold
    precast_delta=p64-hold
    result={
        'teacher_norm_sq':teacher_sq,
        'hold_relative_l2':float(np.linalg.norm(hold-truth)/denominator),
        'm_hold_FP32_relative_l2':float(np.linalg.norm(p32-truth)/denominator),
        'm_hold_FP64_relative_l2':float(np.linalg.norm(p64-truth)/denominator),
        'm_error_in_flow_units_relative_l2':float(np.linalg.norm(m64.reshape(-1)-native_m64)/(sig*denominator)),
        'm_hold_FP32_derived_gain_diagnostic':diagnose_increment(residual,delta),
        'real_coordinate_identity_maxabs':float(np.max(np.abs((p64-truth)+(m64.reshape(-1)-native_m64)/sig))),
        'real_transport_increment_identity_maxabs':float(np.max(np.abs((p64-hold)-transport_increment(
            anchor_input,anchor_flow,anchor_sigma,current_input,current_sigma).reshape(-1)))),
        'FP32_roundtrip_m_error_l2':float(np.linalg.norm(realized_m32.astype(np.float64)-m32.reshape(-1).astype(np.float64))),
        'FP32_roundtrip_m_error_maxabs':float(np.max(np.abs(realized_m32.astype(np.float64)-m32.reshape(-1).astype(np.float64)))),
        'FP32_coordinate_vs_reference_flow_l2':float(np.linalg.norm(p32-p64)),
        'native_m_FP32_vs_real_l2':float(np.linalg.norm(native_m32.astype(np.float64)-native_m64)),
    }
    if response is not None:
        response=np.asarray(response,dtype=np.float64)
        result['rank2_space_oracle']=diagnose_response(residual,response,np.zeros(response.shape[1]))
        # Distinguish the mathematical transport direction from the production
        # FP32-derived direction: rounding can add a small new output component.
        # These teacher oracles are diagnostic and never feed predictions.
        for label,direction in (('FP32_derived',delta),('precast',precast_delta)):
            augmented=np.column_stack((response,direction))
            result['rank2_plus_'+label+'_transport_oracle']=diagnose_response(
                residual,augmented,np.zeros(augmented.shape[1]))
            fit=np.linalg.lstsq(response,direction,rcond=1e-10)[0]
            result[label+'_transport_outside_rank2_norm']=float(np.linalg.norm(direction-response@fit))
    if historical_y is not None:
        y=np.asarray(historical_y,dtype=np.float64)
        result['full_historical_Y_space_oracle']=diagnose_response(residual,y,np.zeros(y.shape[1]))
    return result
