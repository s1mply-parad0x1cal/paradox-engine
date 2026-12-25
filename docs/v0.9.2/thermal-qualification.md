# Radeon thermal qualification

## Current evidence

The [fourth thermal stop](receipts/b/thermal-stops.json) is a pre-maintenance diagnostic. The RX 6900 XT reached 101°C at the first sample over the 100°C stop threshold. The watchdog had signaled the host at 93°C. GPU activity stayed at 99% through the next 311 ms of observations. This is a lower bound on observed board activity, with no attribution to a specific queue. The peak junction-to-edge gap was 45°C. The trace does not establish a cause or confirm firmware throttling. No performance cell was accepted.

## Repeatable measurements

1. Record cooler or interface maintenance, ambient temperature, driver and fan policy with each comparison. Keep model, executable, mode, prefix, voltage, power limit and airflow matched. A change in any of these starts a separate series. The last diagnostic used 266 W, −50 mV and an 85% minimum fan setting. The replay checks actual cap, PWM and RPM. It does not configure cooling.
2. Verify idle router and desktop, then collect a short guarded diagnostic before sustained work. Keep the 74°C setup and 93°C measured pause triggers, 55°C resume, ≤45°C measurement start and 100°C hard stop. A host pause cannot cancel submitted GPU work. Stop on an abort and review the trace before retrying.
3. Keep the timestamped compressed samples under the ignored build directory. Run `python3 -B -m tools.v92.thermal TRACE.jsonl.gz` offline. Match the compressed SHA-256 to the receipt. Keep aborted captures separate. Never compute throughput or J/token from an incomplete run.
4. For completed cells compare prefill and decode separately using the existing rotated repeats and energy integration. Report median and range per mode at matched depth. Compare changes with repeat-to-repeat variation. Investigate reproducible increases in differential, rise rate or throttle activity before attributing them to the thermal interface.

## Interpretation

- Peak differential uses simultaneous junction and edge readings. Loaded differential per watt is the median of sample ratios at ≥95% activity and ≥80% of the cap. Power is averaged by the driver. This transient ratio is not a steady-state thermal resistance.
- Maximum rise is the largest positive junction slope over windows spanning at least 100 ms, using the nearest earlier sample and discarding windows across gaps ≥50 ms. The full trace includes setup. Only the phase-specific reports isolate timed work.
- Fan readings include RPM and raw PWM (0–255). Each host pause is timestamped separately. Post-pause activity counts consecutive ≥95% busy samples until the first lower reading, resume, sampling gap or trace end.
- Thermal spans count contiguous samples with any temperature flag. The driver field is the final 64-bit independent throttle mask in [Linux gpu_metrics v1.3](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h), using [temperature bits 32–47](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/amdgpu_smu.h). Power and current flags are excluded. Missing readings, unsupported layouts and the unavailable sentinel yield null. Sampling can miss short events.

## Post-maintenance results

[Seven conditioning passes and four separate power checks](receipts/b/post-maintenance.json) ran after fitting PTM7950 and moving the workstation within the same room. Ambient temperature was unavailable. Initial idle clocks and power also changed. The first post-service 32K K0 trial used the same 266 W cap, −50 mV offset and 85% fan floor as the aborted pre-service attempt. Its full-run junction peak was 77°C and maximum differential was 23°C. This establishes a change in observed behavior. It cannot isolate the contribution of the new interface or establish why the previous one deteriorated.

| Power cap | Offset | Populated test | Peak junction | Peak differential | Setup temperature flag spans |
|---|---|---|---:|---:|---:|
| 281 W | −50 mV | 32K | 77°C | 23°C | 0 |
| 281 W | −50 mV | 64K | 78°C | 23°C | 0 |
| 281 W | 0 mV | 32K | 79°C | 25°C | 50 |
| 281 W | 0 mV | 64K | 81°C | 26°C | 344 |

All four power checks used a temporary 85% minimum fan command and paced prefix construction. The 0 mV tests cover stock voltage and power with that fan policy. Temperature flags occurred outside timed prefill and decode. They are driver observations, not measurements of lost throughput. The final settings were 281 W, −50 mV and the original fan curve.
