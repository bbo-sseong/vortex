# Stories15M FP32 · 헤드별 블록 병렬화

공동 레포 루트에서 `cd tests/regression/llama2/jwsept`로 이동한 뒤 아래 문서의 명령을 실행합니다. Attention은 헤드 하나를 스레드 16개가 나누어 처리합니다. 기존 llama2 빌드와 별도로 실행합니다.

## FP32 포팅

[커널과 실행 방법](fp32/README.md) · [포팅 단계별 검증](results/fp32_port.csv) · [메모리 최적화](fp32/residency/README.md) · [전송량과 사이클](results/residency.csv)

GEMV, RMSNorm, RoPE, Attention과 Softmax, SwiGLU, Residual을 Vortex에서 실행했습니다. 기존 WSL SimX 실험에서 CPU와 10개 토큰이 모두 일치했고 320,000개 logits의 평균 절대 오차는 4.67×10⁻⁶이었습니다. RMSNorm과 RoPE, 초기 통합 런타임은 실험 당시 기록을 바탕으로 복원했습니다. 복원본의 SimX 재측정은 남아 있습니다.

## FP32 float4 구성 비교

[구성별 측정값](results/config.csv) · [실험 스크립트](gemv_config.py)

클러스터 1개에서 코어 수(C), 코어당 워프 수(W), 워프당 스레드 수(T)를 바꿨습니다. 288×288, 768×288, 288×768, 32000×288을 각각 한 번 측정하고 토큰당 호출 횟수 24, 12, 6, 1을 곱해 합산했습니다.

| 구성 | 토큰당 GEMV 추정 사이클 | 기준 대비 속도 배율 |
|---|---:|---:|
| 1C4W4T | 37,638,446 | 1.000× |
| 1C4W8T | 23,699,983 | 1.588× |
| 1C8W4T | 26,709,291 | 1.409× |
| 2C4W4T | 18,926,699 | 1.989× |

2C4W4T가 네 후보 중 GEMV 사이클이 가장 적었습니다. 전체 추론과 FPGA 보드 성능은 별도 검증이 필요합니다. dot4 결과는 포함하지 않았습니다.

재실행하려면 Vortex 빌드와 해당 소스 트리의 float4 SGEMV가 필요합니다. 아래 명령은 Vortex의 blackbox.sh를 호출해 설정별로 빌드하므로 다른 실험과 빌드 경로를 공유하지 않는 편이 좋습니다.

```bash
python3 gemv_config.py --vortex ~/research/vortex --out config_perf
```
