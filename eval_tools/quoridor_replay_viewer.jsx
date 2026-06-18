import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, SkipBack, SkipForward, Upload, Info } from 'lucide-react';

export default function App() {
  const [matches, setMatches] = useState([]);
  const [activeMatchIdx, setActiveMatchIdx] = useState(0);
  const [currentTurn, setCurrentTurn] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(500); // ms per turn

  // 1. JSON 파일 업로드 핸들러
  const handleFileUpload = (e) => {
    const files = Array.from(e.target.files);
    if (!files.length) return;

    const newMatches = [];
    let filesProcessed = 0;

    files.forEach((file) => {
      const reader = new FileReader();
      reader.onload = (event) => {
        try {
          const jsonData = JSON.parse(event.target.result);
          // JSON 배열이라고 가정 (각 요소가 1턴의 상태)
          if (Array.isArray(jsonData)) {
            newMatches.push({
              id: file.name,
              name: file.name.replace('.json', ''),
              frames: jsonData,
            });
          }
        } catch (err) {
          console.error(`Failed to parse ${file.name}:`, err);
        }
        filesProcessed++;
        if (filesProcessed === files.length) {
          setMatches((prev) => [...prev, ...newMatches]);
          if (matches.length === 0) setActiveMatchIdx(0);
        }
      };
      reader.readAsText(file);
    });
  };

  // 2. 자동 재생 로직
  useEffect(() => {
    let interval = null;
    if (isPlaying && matches.length > 0) {
      const activeMatch = matches[activeMatchIdx];
      interval = setInterval(() => {
        setCurrentTurn((prev) => {
          if (prev >= activeMatch.frames.length - 1) {
            setIsPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, playbackSpeed);
    }
    return () => clearInterval(interval);
  }, [isPlaying, activeMatchIdx, matches, playbackSpeed]);

  // 더미 데이터(테스트용) 생성
  useEffect(() => {
    const mockFrames = [];
    let p1_r = 0, p1_c = 4;
    let p2_r = 8, p2_c = 4;
    
    // 와리가리(제자리걸음)를 치는 상황을 시뮬레이션
    const moves = [
      { p1: [1,4], p2: [8,4], act: "move_down", rew: 2 },
      { p1: [1,4], p2: [7,4], act: "move_up", rew: 2 },
      { p1: [2,4], p2: [7,4], act: "move_down", rew: 2 },
      { p1: [2,4], p2: [6,4], act: "move_up", rew: 2 },
      { p1: [1,4], p2: [6,4], act: "move_up (역주행!)", rew: -2 }, // P1이 역주행
      { p1: [1,4], p2: [6,4], act: "place_wall_h", rew: -0.25, wall_h: [[1,4]] }, 
      { p1: [2,4], p2: [6,4], act: "move_down", rew: 2 },
      { p1: [2,4], p2: [7,4], act: "move_down (역주행!)", rew: -2 }, // P2 역주행
    ];

    let current_h_walls = [];
    moves.forEach((m, idx) => {
      if(m.wall_h) current_h_walls.push(m.wall_h[0]);
      mockFrames.push({
        turn: idx + 1,
        player_turn: idx % 2 === 0 ? "Agent (P1)" : "Opponent (P2)",
        p1_pos: m.p1,
        p2_pos: m.p2,
        h_walls: [...current_h_walls],
        v_walls: [],
        p1_walls_left: 10 - (idx > 4 ? 1 : 0),
        p2_walls_left: 10,
        action: m.act,
        reward: m.rew
      });
    });

    setMatches([{ id: 'mock1', name: 'Mock Data (Oscillation Bug)', frames: mockFrames }]);
  }, []);

  const activeMatch = matches[activeMatchIdx];
  const frame = activeMatch?.frames[currentTurn] || null;

  // 3. 17x17 보드 렌더링 헬퍼
  // 짝수 인덱스는 칸(Cell), 홀수 인덱스는 벽(Wall) 위치입니다.
  const renderBoard = () => {
    if (!frame) return null;

    // 히스토리 트레일(과거 방문 궤적) 계산
    const p1History = {};
    const p2History = {};
    
    for (let i = 0; i <= currentTurn; i++) {
      const f = activeMatch.frames[i];
      if (f.p1_pos) p1History[`${f.p1_pos[0]},${f.p1_pos[1]}`] = i;
      if (f.p2_pos) p2History[`${f.p2_pos[0]},${f.p2_pos[1]}`] = i;
    }

    // 벽 위치 매핑
    const isHWall = (r, c) => frame.h_walls?.some(w => w[0] === r && (w[1] === c || w[1] + 1 === c));
    const isVWall = (r, c) => frame.v_walls?.some(w => (w[0] === r || w[0] + 1 === r) && w[1] === c);

    const cells = [];
    for (let r = 0; r < 17; r++) {
      for (let c = 0; c < 17; c++) {
        const isCell = r % 2 === 0 && c % 2 === 0;
        const isRowWall = r % 2 === 1 && c % 2 === 0;
        const isColWall = r % 2 === 0 && c % 2 === 1;
        const isIntersection = r % 2 === 1 && c % 2 === 1;

        const cellRow = r / 2;
        const cellCol = c / 2;
        const key = `${r}-${c}`;

        let bgColor = "bg-gray-100";
        let content = null;

        if (isCell) {
          bgColor = "bg-white border border-gray-200 shadow-sm rounded-sm flex items-center justify-center relative";
          
          // 플레이어 말 렌더링
          const isP1 = frame.p1_pos?.[0] === cellRow && frame.p1_pos?.[1] === cellCol;
          const isP2 = frame.p2_pos?.[0] === cellRow && frame.p2_pos?.[1] === cellCol;
          
          // 히스토리 트레일 (바둑식 번호 표기)
          const p1Turn = p1History[`${cellRow},${cellCol}`];
          const p2Turn = p2History[`${cellRow},${cellCol}`];

          if (isP1) {
            content = <div className="w-6 h-6 bg-blue-500 rounded-full shadow-md border-2 border-blue-700 z-10 flex items-center justify-center text-white text-xs font-bold">P1</div>;
          } else if (p1Turn !== undefined) {
            content = <div className="w-5 h-5 bg-blue-100 rounded-full flex items-center justify-center text-blue-800 text-xs font-bold opacity-60 absolute">{p1Turn}</div>;
          }

          if (isP2) {
             content = <div className="w-6 h-6 bg-red-500 rounded-full shadow-md border-2 border-red-700 z-10 flex items-center justify-center text-white text-xs font-bold">P2</div>;
          } else if (p2Turn !== undefined && !isP1 && p1Turn === undefined) {
             content = <div className="w-5 h-5 bg-red-100 rounded-full flex items-center justify-center text-red-800 text-xs font-bold opacity-60 absolute">{p2Turn}</div>;
          }
        } 
        else if (isRowWall) { // 가로 벽 슬롯
          const wRow = (r - 1) / 2;
          const wCol = c / 2;
          if (isHWall(wRow, wCol)) bgColor = "bg-amber-800";
          else bgColor = "bg-gray-200";
        } 
        else if (isColWall) { // 세로 벽 슬롯
          const wRow = r / 2;
          const wCol = (c - 1) / 2;
          if (isVWall(wRow, wCol)) bgColor = "bg-amber-800";
          else bgColor = "bg-gray-200";
        } 
        else if (isIntersection) { // 교차점
          const wRow = (r - 1) / 2;
          const wCol = (c - 1) / 2;
          // 가로 벽이나 세로 벽이 지나가면 교차점도 칠해줌
          if (isHWall(wRow, wCol) || isVWall(wRow, wCol)) bgColor = "bg-amber-800";
          else bgColor = "bg-gray-300";
        }

        cells.push(<div key={key} className={`${bgColor} w-full h-full`} />);
      }
    }
    return cells;
  };

  return (
    <div className="flex h-screen bg-gray-50 text-gray-800 font-sans">
      {/* 왼쪽: 보드 및 컨트롤 패널 */}
      <div className="flex-1 flex flex-col items-center justify-center p-6">
        
        {/* 상단 컨트롤 (파일 업로드 & 대국 선택) */}
        <div className="w-full max-w-3xl flex justify-between items-center mb-6 bg-white p-4 rounded-xl shadow-sm">
          <div className="flex items-center space-x-4">
            <label className="cursor-pointer bg-indigo-600 hover:bg-indigo-700 text-white px-4 py-2 rounded-lg flex items-center shadow-sm transition-colors text-sm font-medium">
              <Upload className="w-4 h-4 mr-2" />
              <span>로그 파일 업로드 (.json)</span>
              <input type="file" multiple accept=".json" className="hidden" onChange={handleFileUpload} />
            </label>
            <select 
              className="bg-gray-100 border border-gray-300 text-gray-700 py-2 px-4 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500 text-sm font-medium"
              value={activeMatchIdx}
              onChange={(e) => {
                setActiveMatchIdx(Number(e.target.value));
                setCurrentTurn(0);
                setIsPlaying(false);
              }}
            >
              {matches.map((m, idx) => (
                <option key={idx} value={idx}>{m.name} ({m.frames.length} turns)</option>
              ))}
              {matches.length === 0 && <option>업로드된 파일 없음</option>}
            </select>
          </div>
          {matches.length > 0 && (
            <div className="text-sm text-gray-500 font-medium">
              총 {matches.length}개의 대국 로드됨
            </div>
          )}
        </div>

        {/* 쿼리도 보드 (17x17 Grid) */}
        <div className="bg-gray-200 p-2 rounded-xl shadow-inner mb-6">
          <div 
            className="grid bg-gray-300 border-4 border-amber-900"
            style={{ 
              gridTemplateColumns: "repeat(8, 40px 10px) 40px",
              gridTemplateRows: "repeat(8, 40px 10px) 40px"
            }}
          >
            {renderBoard()}
          </div>
        </div>

        {/* 하단 재생 컨트롤 */}
        {activeMatch && (
          <div className="w-full max-w-3xl bg-white p-6 rounded-xl shadow-sm flex flex-col space-y-4">
            <div className="flex items-center space-x-4">
              <button onClick={() => setCurrentTurn(Math.max(0, currentTurn - 1))} className="p-2 bg-gray-100 hover:bg-gray-200 rounded-full transition">
                <SkipBack className="w-5 h-5 text-gray-600" />
              </button>
              <button onClick={() => setIsPlaying(!isPlaying)} className="p-4 bg-indigo-600 hover:bg-indigo-700 rounded-full shadow-md transition text-white">
                {isPlaying ? <Pause className="w-6 h-6" /> : <Play className="w-6 h-6 ml-1" />}
              </button>
              <button onClick={() => setCurrentTurn(Math.min(activeMatch.frames.length - 1, currentTurn + 1))} className="p-2 bg-gray-100 hover:bg-gray-200 rounded-full transition">
                <SkipForward className="w-5 h-5 text-gray-600" />
              </button>
              
              <div className="flex-1 px-4 flex items-center space-x-4">
                <span className="text-sm font-bold text-gray-600 min-w-[3rem]">Turn {currentTurn}</span>
                <input 
                  type="range" 
                  min="0" 
                  max={activeMatch.frames.length - 1} 
                  value={currentTurn}
                  onChange={(e) => setCurrentTurn(Number(e.target.value))}
                  className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                />
                <span className="text-sm font-bold text-gray-600 min-w-[3rem]">{activeMatch.frames.length - 1}</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* 우측: 정보 패널 */}
      <div className="w-80 bg-white border-l border-gray-200 p-6 flex flex-col overflow-y-auto">
        <h2 className="text-xl font-extrabold text-gray-800 mb-6 flex items-center">
          <Info className="w-6 h-6 mr-2 text-indigo-600" />
          상태 정보 (Turn {currentTurn})
        </h2>

        {frame ? (
          <div className="space-y-6">
            <div className="bg-gray-50 p-4 rounded-xl border border-gray-100">
              <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-1">Active Player</h3>
              <p className={`text-lg font-bold ${frame.player_turn?.includes('P1') ? 'text-blue-600' : 'text-red-600'}`}>
                {frame.player_turn || "Unknown"}
              </p>
            </div>

            <div className="bg-indigo-50 p-4 rounded-xl border border-indigo-100">
              <h3 className="text-xs font-bold text-indigo-400 uppercase tracking-wider mb-1">Action & Reward</h3>
              <p className="text-md font-bold text-indigo-900 mb-2">행동: <span className="text-indigo-600">{frame.action || "None"}</span></p>
              <div className="flex items-center">
                <span className="text-sm font-bold text-indigo-900 mr-2">획득 보상:</span>
                <span className={`px-2 py-1 rounded text-sm font-bold ${frame.reward > 0 ? 'bg-green-100 text-green-700' : frame.reward < 0 ? 'bg-red-100 text-red-700' : 'bg-gray-200 text-gray-700'}`}>
                  {frame.reward > 0 ? '+' : ''}{frame.reward !== undefined ? frame.reward.toFixed(2) : "0.00"}
                </span>
              </div>
            </div>

            <div>
              <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-3">Resources (Walls)</h3>
              <div className="flex justify-between items-center bg-blue-50 p-3 rounded-lg border border-blue-100 mb-2">
                <span className="text-sm font-bold text-blue-800">Agent (P1)</span>
                <span className="text-lg font-black text-blue-600">{frame.p1_walls_left ?? 10}</span>
              </div>
              <div className="flex justify-between items-center bg-red-50 p-3 rounded-lg border border-red-100">
                <span className="text-sm font-bold text-red-800">Opponent (P2)</span>
                <span className="text-lg font-black text-red-600">{frame.p2_walls_left ?? 10}</span>
              </div>
            </div>
            
            <div className="mt-8 p-4 bg-yellow-50 rounded-xl border border-yellow-200 text-sm text-yellow-800">
              <p className="font-bold mb-1">💡 디버깅 팁</p>
              <p>보드 위에 연하게 표시되는 숫자는 해당 플레이어가 과거에 방문했던 턴(Turn) 번호입니다. 같은 칸에 숫자가 여러 겹 쌓여있다면 에이전트가 제자리걸음을 하고 있다는 뜻입니다。</p>
            </div>
          </div>
        ) : (
          <div className="text-gray-400 text-sm text-center mt-10">
            JSON 로그 파일을 업로드하면<br/>여기에 상태 정보가 표시됩니다。
          </div>
        )}
      </div>
    </div>
  );
}
