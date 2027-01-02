# Vortex의 FP32 Attention 실습

기존 llama2-vortex에서 GEMV, RMSNorm, RoPE까지 연결한 뒤 사용하는 코드입니다. 한 번에 한 토큰을 처리하며 Stories15M의 최대 길이 256을 기준으로 작성했습니다.

## 실행

`tests/regression/llama2/jwsept`에서 실행합니다.

```bash
cd fp32
source ~/research/llama2.c/.venv/bin/activate
python3 attention/run.py test
```

이 명령은 기존 Vortex 설치 경로인 ~/research/vortex/build를 사용합니다. 위치가 다르면 VORTEX_BUILD_DIR 환경 변수에 빌드 경로를 지정합니다. 커널은 tests/regression 아래 임시 빌드 폴더에서 만든 뒤 attention/build에 저장합니다. 호스트 프로그램은 g++와 pkg-config를 씁니다. SimX에서 실행한 마지막 줄이 `22/22 cases passed. PASSED!`이면 단독 검증을 통과한 것입니다. PERF는 여러 케이스의 합계입니다.

## 계산 순서

Stories15M의 한 층에서 현재 Q는 6개 헤드에 각각 48개 성분이 있습니다. 위치가 1일 때 한 헤드는 다음을 계산합니다.

1. 현재 Q와 위치 0, 1의 K를 각각 내적하고 √48로 나눕니다.
2. 두 점수에서 최댓값을 빼고 지수 함수를 적용한 뒤 합으로 나눕니다. 예를 들어 확률이 0.7과 0.3이면 두 위치의 가중치 합은 1입니다.
3. 각 출력 성분은 0.7 × V[0] + 0.3 × V[1]의 해당 성분입니다. 여섯 헤드의 출력을 이어 288개 값을 만들고 다음 출력 투영 GEMV에 전달합니다.

kernel.cpp의 한 블록이 헤드 하나를 맡습니다. 스레드 16개가 위치별 점수를 나눠 계산합니다. 최댓값을 구할 때 일이 없는 스레드는 -FLT_MAX, 합을 구할 때는 0을 내고 모든 동기화에 참여합니다. Softmax 결과를 공유한 뒤 각 스레드는 48개 중 3개 출력 성분을 맡습니다. 블록별 공유 메모리는 (16 + 256) × 4 = 1,088바이트입니다.

## 코드와 검증

- common.h와 Kernel.mk는 커널 인자와 빌드 설정을 정의합니다.
- attention_host.h와 vortex_attention.cpp는 기존 장치와 큐를 함께 사용합니다. 호스트의 K와 V는 현재 층의 시작 주소입니다. 장치의 층별 캐시는 별도 공간이며, 순차 실행 때 현재 위치의 회전을 마친 K와 원래 V만 추가합니다. 같은 층에서 위치를 건너뛰면 CPU에 보관한 전체 유효 구간을 다시 복사합니다. 독립 문장마다 pos=0부터 시작합니다.
- test_attention.cpp는 CPU 방식과 병렬 커널의 출력 벡터 및 Softmax 확률을 비교합니다. 허용 절대 오차는 1e-4, 각 헤드의 확률 합과 1의 차이는 1e-5 이내로 정했습니다. 합성 입력으로 KV 헤드 6개와 2개, 서로 다른 층, 위치 0·1·15·16·17·255, 큰 음수 점수와 새 문장 시작을 확인합니다. 확률을 읽지 않는 연동 경로도 테스트합니다.
- run.py는 빌드와 실행을 담당합니다. 단독 검증은 모델 파일을 읽지 않습니다.

## RoPE 연동본에 추가하기

```bash
 # fp32 디렉터리에서 prepare.py 실행 후
python3 attention/run.py model
```

이 명령은 단독 테스트를 다시 통과한 뒤 run_vortex_rope.c와 vortex_runtime_rope.cpp를 읽고, attention/build 안에 새 C 및 C++ 파일을 생성합니다. 기존 파일을 수정하지 않습니다. 직접 수정할 때는 build 안의 자동 생성 파일 대신 원본 코드나 run.py를 수정합니다.

기존 kernel.vxbin, rmsnorm/kernel.vxbin, rope/kernel.vxbin, stories15M.bin, tokenizer.bin과 verify10/cpu 및 verify_rope/vortex의 logits_0.bin, logits_1.bin이 필요합니다. 이전 실험과 같은 GEMV 커널을 사용하세요. 기존 소스에 Attention 주석 또는 logits 저장 코드가 없으면 통합을 중단합니다.

2토큰을 생성한 후 verify_attention/vortex_*에 결과와 로그를 저장합니다. NumPy로 총 64,000개 점수의 오차를 구하고 CPU 및 RoPE 연동본과 토큰 ID를 비교합니다. 현재 경로는 Greedy 방식으로 가장 큰 점수를 선택합니다. 토큰이 달라지면 그다음 위치부터는 입력 문맥도 달라질 수 있습니다.

CPU 쪽 KV 사본은 기존 흐름을 위해 유지합니다. Attention 출력은 호스트로 돌아가며 SwiGLU, Residual 등도 아직 CPU에서 실행합니다. 아직 전체 모델이 장치에 상주하는 구조는 아닙니다.

## 참고한 코드

- karpathy/llama2.c의 run.c에서 forward와 softmax
- rogerallen/llama2.cu의 run.cu에서 multi_head_attention_kernel과 softmax_gpu
- vortexgpgpu/vortex의 vx_spawn2.h, vortex2.h 및 tests/regression/common.mk
