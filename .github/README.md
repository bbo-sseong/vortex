# Vortex GPGPU · SKKU URP fork

[vortexgpgpu/vortex](https://github.com/vortexgpgpu/vortex)를 fork해 학부 연구(URP)를 진행하는 저장소다.
Vortex 자체에 대한 설명은 [upstream README](https://github.com/vortexgpgpu/vortex#readme)에 있다.

## 2026 겨울 URP (진행 중)

- 주제: Vortex 기반 LLM 추론 및 int8 명령어 확장
- 목표: llama2.c 계열 model의 GEMV와 attention을 Vortex에서 실행하고, fp32, int8, int8+dot4를 비교한다.
- 순서: simx → RTL(rtlsim) → U250 board
- 기준 upstream commit: [`1061088`](https://github.com/vortexgpgpu/vortex/commit/1061088aa91bd6f295d91945832acdc8408223c4) (2026-11-20). 모든 측정은 이 commit을 기준으로 한다.

## 진행 상황

- [x] `matmul`을 Vortex에서 실행 ([`tests/regression/llama2`](../tests/regression/llama2))
- [ ] tensor core GEMV와 dot4 비교 (simx)
- [ ] fp32, int8, int8+dot4 GEMV kernel
- [ ] RTL에 dot4 추가
- [ ] U250 board에서 실행

## llama2 실행

`~/models`에 `stories15M.bin`과 `tokenizer.bin`을 두고, build 폴더에서 실행한다.

```bash
make -C tests/regression/llama2 run-simx
```

token 4개를 만들고, 모든 `matmul` 결과를 CPU 계산과 비교한다. 모두 맞으면 `PASSED!`가 나온다. 약 7분 걸린다.
