# Quoridor Replay Viewer

이 폴더는 React + Vite 기반으로 `eval_tools/quoridor_replay_viewer.jsx`를 실행할 수 있는 간단한 뷰어 앱입니다.

## 실행 방법

1. `viewer` 디렉터리로 이동

```bash
cd c:\Users\PNU_RML\github-repo\RL-quoridor-agent-develop\viewer
```

2. 의존성 설치

```bash
npm install
```

3. 개발 서버 실행

```bash
npm run dev
```

4. 브라우저에서 열기

`npm run dev` 실행 후 출력되는 로컬 주소(예: `http://localhost:5173`)를 브라우저에서 엽니다.

## JSON 업로드

- 업로드 가능한 파일 형식: `.json`
- JSON은 각 턴(frame)을 요소로 가진 배열이어야 합니다.

## 참고

- Node.js와 npm이 설치되어 있어야 합니다.
- Tailwind가 없으므로 앱 스타일이 기본으로만 렌더링됩니다.
