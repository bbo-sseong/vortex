# Vortex FP32 메모리 최적화 실험

이 패키지는 기존 stories15M 프로젝트에서 실행한다. 기존 소스와 검증 결과는 유지하고 새 실행마다 `verify_residency/n숫자_임의문자열/`을 만든다. Vortex 커널 바이너리와 모델은 포함하지 않는다.

## WSL 실행

기존 FP32 10토큰 통합 검증을 완료한 폴더에서 시작한다. `tests/regression/llama2/jwsept`에서 다음을 실행한다.

```bash
cd fp32
source ~/research/llama2.c/.venv/bin/activate
python3 residency/run.py 1 -n 2
```

첫 출력에서 `uploads=43 hits=43 weight_bytes=60751872`, CPU 토큰 2/2, 기존 Vortex와 오차 0, `Stage 1 PASS`를 확인한다. 1토큰은 재사용을 검증할 수 없어서 2토큰부터 시작한다.

각 단계를 따로 확인하려면 이어서 아래 명령을 한 줄씩 실행한다. 단계 번호는 누적 적용 범위다. 각 프로세스가 새로 시작하므로 가중치는 프로세스별로 처음 한 번씩 복사한다.

```bash
python3 residency/run.py 2 -n 2
python3 residency/run.py 3 -n 2
```

정식 비교는 아래 명령을 한 번 실행한다. 기준선과 세 실험을 차례로 실행하고 실패한 단계에서 멈춘다. SimX에서 10토큰 추론을 총 4번 수행하므로 오래 걸릴 수 있다.

```bash
python3 residency/run.py all -n 10
```

## 변경 사항과 판단 기준

| 단계 | 변경 내용 | 확인할 지표 |
|---|---|---|
| 0 | 기존 런타임에 카운터만 추가 | 첫 비교 기준, GEMV 43회/토큰 |
| 1 | 읽기 전용 GEMV 행렬을 처음 쓸 때 장치로 복사하고 추론 종료까지 보관 | weight_bytes, uploads, hits |
| 2 | 1단계 유지. GEMV, RMSNorm, RoPE의 크기와 접근 권한이 같은 임시 버퍼를 연산 완료 후 재사용 | allocs 감소, h2d·d2h 유지 |
| 3 | K·V를 장치 캐시에 직접 기록하고 중간 벡터를 장치 주소로 전달. RMSNorm 가중치도 상주 | h2d, d2h 감소. 2단계 임시 버퍼 풀을 이름별 고정 버퍼로 대체하므로 reuses는 0 |

10토큰 이론값은 GEMV 행렬 합계 60,751,872바이트 × 10회에서 1회로 감소한다. h2d·d2h는 애플리케이션의 명시적 write·read 호출 바이트 합계다. 내부 커널 인자나 실제 버스 트래픽은 포함하지 않는다. 3단계는 초기 행렬과 RMSNorm 가중치를 제외하고 토큰당 임베딩 1,152바이트를 보내고 logits 128,000바이트를 받는다. 계산 커널은 유지한다. 각 커널 완료를 기다린 뒤 다음 버퍼를 사용하며 비동기 중첩은 적용하지 않았다. 실행시간, SimX 사이클, 실제 FPGA 성능은 서로 구별한다.

## 전제 및 문제 해결

- 고정 헤더 `288, 768, 6, 6, 6, 32000, 256`인 FP32 stories15M 전용이다. 모델 한 개, 단일 큐, 순차 추론, 온도 0으로 고정한다. 가중치 키는 호스트 주소와 바이트 수이므로 체크포인트를 교체하거나 가중치를 수정하면 캐시를 비워야 한다.
- 가중치만 약 57.94 MiB가 필요하다. KV 캐시, 커널, 작업 버퍼, 정렬 등 추가 장치 메모리가 필요하다. 장치 메모리가 부족하면 실패한 단계의 로그를 확인한다.
- 기존 `elementwise/build/{model.c,runtime.cpp,elementwise.vxbin}`, `attention/build/kernel.vxbin`, `attention/vortex_attention.cpp`, `elementwise/host.cpp`, GEMV·RMSNorm·RoPE의 기존 바이너리 및 각 연산의 헤더가 필요하다. `kernel.vxbin`은 통합 검증 때와 같은 FP32 GEMV로 유지한다.
- `verify10/cpu`와 `verify_elementwise10/vortex_*`의 기존 logits를 비교한다. 다른 기준 폴더는 `--baseline verify_elementwise10/폴더명`으로 지정한다. CPU와 토큰이 같아야 하며, 연산 순서가 동일하므로 기존 Vortex와 모든 FP32 비트가 같은지 엄격하게 검사한다. 차이가 나면 원인을 확인한 뒤 다음 단계로 넘어간다.
- `summary.csv`에는 통과한 단계만 기록한다. 각 단계 폴더의 `result.txt`에는 모델 실행 로그가 있다. wall_seconds는 컴파일을 제외하고 초기화, 추론, logits 파일 저장 및 종료를 포함한다.
- `VORTEX_BUILD_DIR` 기본값은 `~/research/vortex/build`이다. 실제 Vortex 설치에서 런타임 소스 형태가 다르면 안전하게 중단한다. 생성한 코드만 변경하고 원본 폴더에 파일을 덮어쓰지 않는다.
- [기존 WSL SimX 2토큰 실험 결과](../../results/residency.csv)와 [복원 범위](../README.md)를 참고한다.
