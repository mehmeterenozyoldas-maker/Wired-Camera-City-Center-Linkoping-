import React, { useState } from 'react';
import Sculpture from './components/Sculpture';
import { Settings2, Activity, Cpu, Layers, Clock, Eye } from 'lucide-react';

export default function App() {
  const [started, setStarted] = useState(false);
  const [fps, setFps] = useState('0 ms');
  
  // Controls state
  const [delay, setDelay] = useState(20);
  const [decoherence, setDecoherence] = useState(2.5);
  const [waveAmplitude, setWaveAmplitude] = useState(0.5);
  const [orbitAngle, setOrbitAngle] = useState(0);

  return (
    <div className="relative w-full h-screen bg-black overflow-hidden font-mono text-slate-200">
      {!started ? (
        <div className="absolute inset-0 z-50 flex flex-col items-center justify-center bg-black/90 p-6 text-center">
          <h2 className="text-3xl md:text-5xl font-light text-white mb-6 tracking-tight">
            Entangled Spatiotemporal Manifolds
          </h2>
          <p className="max-w-2xl text-sm md:text-base leading-relaxed text-slate-400 mb-10">
            A PhD-level WebGPU framework for real-time volumetric video processing.<br/><br/>
            This simulation captures video into a 60-frame VRAM tensor buffer. A compute shader evaluates optical flow and applies simulated Schrödinger wave mechanics to 262,144 particles simultaneously at 60 FPS, rendering a hyper-dimensional point cloud of the observer.
          </p>
          <button 
            onClick={() => setStarted(true)}
            className="px-8 py-4 border border-emerald-500 bg-emerald-500/10 text-emerald-400 font-medium uppercase tracking-widest hover:bg-emerald-500 hover:text-black hover:shadow-[0_0_20px_rgba(16,185,129,0.4)] transition-all duration-300 rounded-sm"
          >
            Initialize Tensor Simulation
          </button>
        </div>
      ) : (
        <>
          {/* Dashboard */}
          <div className="absolute top-6 left-6 w-80 bg-slate-950/75 border border-white/10 rounded-xl backdrop-blur-md p-5 shadow-2xl z-10 pointer-events-none">
            <h1 className="flex items-center gap-2 text-xs font-bold text-white tracking-widest uppercase border-b border-white/10 pb-3 mb-4">
              <Activity className="w-4 h-4 text-emerald-400" />
              Runtime Metrics
            </h1>
            <div className="space-y-3">
              <div className="flex justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-slate-400"><Cpu className="w-3 h-3"/> Architecture</span> 
                <span className="text-emerald-400 font-bold">WebGPU / WGSL</span>
              </div>
              <div className="flex justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-slate-400"><Layers className="w-3 h-3"/> Particle Lattice</span> 
                <span className="text-emerald-400 font-bold">512 x 512 (262k)</span>
              </div>
              <div className="flex justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-slate-400"><Clock className="w-3 h-3"/> VRAM History</span> 
                <span className="text-emerald-400 font-bold">60 Frames</span>
              </div>
              <div className="flex justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-slate-400"><Settings2 className="w-3 h-3"/> Compute Dispatch</span> 
                <span className="text-emerald-400 font-bold">1,024 Workgroups</span>
              </div>
              <div className="flex justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-slate-400"><Eye className="w-3 h-3"/> Frame Delta</span> 
                <span className="text-emerald-400 font-bold">{fps}</span>
              </div>
            </div>
          </div>

          {/* Controls */}
          <div className="absolute bottom-6 left-1/2 -translate-x-1/2 flex flex-wrap gap-6 bg-slate-950/75 border border-white/10 rounded-xl backdrop-blur-md p-5 shadow-2xl z-10 items-center justify-center w-[90%] max-w-4xl">
            <div className="flex flex-col gap-2 w-48">
              <label className="text-[10px] uppercase tracking-wider text-slate-400 flex justify-between">
                <span>Temporal Stride</span>
                <span className="text-emerald-400">{delay}</span>
              </label>
              <input 
                type="range" min="0" max="59" value={delay} onChange={e => setDelay(Number(e.target.value))}
                className="w-full h-1 bg-white/20 rounded-full appearance-none [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-emerald-400 [&::-webkit-slider-thumb]:cursor-pointer"
              />
            </div>
            
            <div className="flex flex-col gap-2 w-48">
              <label className="text-[10px] uppercase tracking-wider text-slate-400 flex justify-between">
                <span>Decoherence Scale</span>
                <span className="text-emerald-400">{decoherence}</span>
              </label>
              <input 
                type="range" min="0" max="10" step="0.1" value={decoherence} onChange={e => setDecoherence(Number(e.target.value))}
                className="w-full h-1 bg-white/20 rounded-full appearance-none [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-emerald-400 [&::-webkit-slider-thumb]:cursor-pointer"
              />
            </div>

            <div className="flex flex-col gap-2 w-48">
              <label className="text-[10px] uppercase tracking-wider text-slate-400 flex justify-between">
                <span>Quantum Amplitude</span>
                <span className="text-emerald-400">{waveAmplitude}</span>
              </label>
              <input 
                type="range" min="0" max="5" step="0.1" value={waveAmplitude} onChange={e => setWaveAmplitude(Number(e.target.value))}
                className="w-full h-1 bg-white/20 rounded-full appearance-none [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-emerald-400 [&::-webkit-slider-thumb]:cursor-pointer"
              />
            </div>

            <div className="flex flex-col gap-2 w-48">
              <label className="text-[10px] uppercase tracking-wider text-slate-400 flex justify-between">
                <span>Orbital Angle</span>
                <span className="text-emerald-400">{orbitAngle}</span>
              </label>
              <input 
                type="range" min="-3.14" max="3.14" step="0.01" value={orbitAngle} onChange={e => setOrbitAngle(Number(e.target.value))}
                className="w-full h-1 bg-white/20 rounded-full appearance-none [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-emerald-400 [&::-webkit-slider-thumb]:cursor-pointer"
              />
            </div>
          </div>

          <Sculpture 
            delay={delay}
            decoherence={decoherence}
            waveAmplitude={waveAmplitude}
            orbitAngle={orbitAngle}
            onFpsUpdate={setFps}
          />
        </>
      )}
    </div>
  );
}
