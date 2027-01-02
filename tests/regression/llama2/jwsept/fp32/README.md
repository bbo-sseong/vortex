# Stories15M FP32 포팅

[llama2.c](https://github.com/karpathy/llama2.c)의 추론 코드와 [llama2.cu](https://github.com/rogerallen/llama2.cu)의 병렬화 방식을 참고해 [Vortex](https://github.com/vortexgpgpu/vortex)용으로 옮겼습니다. CPU가 토큰화, 임베딩 조회와 다음 토큰 선택을 담당합니다. Vortex는 6개 층의 주요 연산과 분류기 GEMV를 실행합니다.

## 소스와 측정값의 출처

- [Attention 및 Softmax](attention/), [SwiGLU 및 Residual](elementwise/), [메모리 최적화](residency/)는 실험 패키지를 기반으로 합니다. 저장소 경로에 맞춰 문서와 기준 결과 폴더 탐색을 정리했습니다.
- **복원본**인 [RMSNorm](rmsnorm/), [RoPE](rope/), [통합 런타임](vortex_runtime_rope.cpp), [10토큰 실행 스크립트](elementwise/run10.py)는 WSL 코드 조각과 호출 기록을 바탕으로 다시 작성했습니다. 원본과 바이트 단위로 동일하다고 보장할 수 없습니다.
- [prepare.py](prepare.py)와 [단독 검사](test_norm_rope.cpp)는 복원본을 실행하고 검증하기 위해 추가했습니다. GEMV는 저장소의 [FP32 float4](../kernels/fp32_float4/)를 그대로 사용합니다.
- [포팅 결과](../results/fp32_port.csv)와 [최적화 결과](../results/residency.csv)는 복원 전 WSL SimX 로그에서 옮겼습니다. 복원 후에는 합성 입력과 CPU 모의 런타임으로 커널, 통합 실행, 단계별 출력과 전송량을 확인했습니다. SimX 및 U250에서 복원본을 재검증해야 합니다.

## 실행 순서

Linux 또는 WSL에서 GCC, G++, Make, pkg-config, Python 3, NumPy, vortex2.h와 vx_spawn2.h를 지원하는 Vortex 빌드가 필요합니다. Vortex 빌드의 tests/regression 아래에 임시 디렉터리를 만들 수 있어야 합니다. `tests/regression/llama2/jwsept`에서 시작합니다.

```bash
cd fp32
export VORTEX_BUILD_DIR="$HOME/research/vortex/build"
python3 prepare.py --test-only
python3 attention/run.py test
python3 elementwise/run.py test
```

모델 검증에는 원본 FP32 stories15M.bin과 tokenizer.bin, llama2.c의 run.c가 필요합니다. 헤더는 288, 768, 6, 6, 6, 32000, 256을 사용합니다. 아래 명령은 새로 받은 저장소의 fp32 디렉터리에서 실행합니다.

```bash
ln -s ~/research/llama2.c/stories15M.bin .
ln -s ~/research/llama2.c/tokenizer.bin .
python3 prepare.py --run-c ~/research/llama2.c/run.c
python3 attention/run.py model
python3 elementwise/run.py model
python3 elementwise/run10.py model
python3 residency/run.py all -n 2
```

1. prepare.py는 외부 run.c를 읽어 로컬 검증 코드를 생성합니다. CPU 10토큰과 RoPE까지 포팅한 2토큰의 점수를 저장합니다. run.c의 함수 이름과 주석이 다르면 생성이 중단될 수 있습니다.
2. Attention 실행은 이전 단계와 CPU를 각각 대조합니다. 이후 SwiGLU와 Residual을 추가해 2토큰과 10토큰을 확인합니다. 10토큰에서는 CPU와 32만 개 점수를 비교합니다.
3. 최적화 검사는 기준선과 세 단계를 실행합니다. 10토큰 결과 폴더가 여러 개라면 마지막 명령에 `--baseline verify_elementwise10/vortex_폴더명`을 추가합니다. 각 실행은 별도 폴더에 기록됩니다.

## 실험 해석

기존 SimX 2토큰 실험에서 가중치 43개는 첫 토큰에 한 번씩 업로드하고 다음 토큰에서 모두 재사용했습니다. 임시 버퍼를 재사용하자 할당은 323회에서 57회로 줄었습니다. 중간 결과를 장치에 유지한 단계에서는 CPU로 읽는 데이터가 534,784바이트에서 256,000바이트로 줄어 토큰당 logits 32,000개만 남았습니다. 세 단계 모두 약 1억 사이클을 기록했습니다. 전송량 감소만으로 보드에서의 속도 향상을 판단하기는 어렵습니다.
