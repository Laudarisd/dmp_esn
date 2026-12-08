    function createRNG(seed) {
      let a = seed >>> 0;
      return function () {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    // =========================================================================
    // 2. TIME-SERIES BENCHMARK GENERATORS (Mackey-Glass alpha=30 & Multi-Sine)
    // =========================================================================
    function generateTimeSeries(type, totalLen = 780, warmup = 400) {
      let raw = new Float64Array(totalLen);
      if (type === 'mackey') {
        // Mackey-Glass Chaotic System (Paper Eq. 19):
        //   do(t)/dt = 0.2 * o(t - alpha) / (1 + o(t - alpha)^10) - 0.1 * o(t)
        // Delay parameter alpha = 30 produces chaotic dynamics requiring memory.
        const alpha = 30;
        // `warmup` samples are discarded so the series starts on the chaotic attractor.
        const N = totalLen + warmup + alpha;
        const x = new Float64Array(N);
        for (let i = 0; i <= alpha; i++) x[i] = 1.2 + 0.05 * Math.sin(i * 0.2);
        for (let t = alpha; t < N - 1; t++) {
          const xTau = x[t - alpha];
          const dx = (0.2 * xTau) / (1.0 + Math.pow(xTau, 10)) - 0.1 * x[t];
          x[t + 1] = x[t] + dx; // Euler integration with dt = 1.0
        }
        for (let i = 0; i < totalLen; i++) raw[i] = x[i + warmup + alpha];
      } else {
        // Non-stationary Multi-Frequency Sine Wave benchmark
        for (let t = 0; t < totalLen; t++) {
          const env = 0.7 + 0.3 * Math.sin(0.015 * t);
          raw[t] = env * (Math.sin(0.11 * t) + 0.55 * Math.sin(0.27 * t + 0.8) + 0.3 * Math.cos(0.05 * t));
        }
      }

      // Fixed chronological split (Section 4): 10% washout, 70% training, 20% testing
      const washoutLen = Math.floor(totalLen * 0.10);
      const trainLen = Math.floor(totalLen * 0.70);
      const testLen = totalLen - washoutLen - trainLen;

      // Linearly scale series to [-1, 1] using ONLY washout + training statistics
      // to strictly prevent test-set leakage (Section 4).
      let minVal = Infinity, maxVal = -Infinity;
      for (let i = 0; i < washoutLen + trainLen; i++) {
        if (raw[i] < minVal) minVal = raw[i];
        if (raw[i] > maxVal) maxVal = raw[i];
      }
      const span = maxVal - minVal || 1;
      const series = new Float64Array(totalLen);
      for (let i = 0; i < totalLen; i++) {
        series[i] = 2 * ((raw[i] - minVal) / span) - 1;
      }
      return { series, washoutLen, trainLen, testLen };
    }

    // =========================================================================
    // 3. LINEAR ALGEBRA UTILITIES (Spectral Radius, Ridge Solver, Jacobi Eigen)
    // =========================================================================
    // Estimates the spectral radius rho(W) = max |lambda_i(W)| via two-step
    // power iteration (handles both real and complex-conjugate dominant modes).
    function estimateSpectralRadius(W, N) {
      let v = new Float64Array(N);
      for (let i = 0; i < N; i++) v[i] = Math.sin(i * 1.7 + 0.5);
      let norm = Math.hypot(...v) || 1;
      for (let i = 0; i < N; i++) v[i] /= norm;

      let rho = 0;
      const w1 = new Float64Array(N);
      const w2 = new Float64Array(N);
      for (let iter = 0; iter < 55; iter++) {
        for (let i = 0; i < N; i++) {
          let sum = 0;
          const rowOff = i * N;
          for (let j = 0; j < N; j++) sum += W[rowOff + j] * v[j];
          w1[i] = sum;
        }
        const n1 = Math.hypot(...w1);
        if (n1 < 1e-12) return 0;
        for (let i = 0; i < N; i++) {
          let sum = 0;
          const rowOff = i * N;
          for (let j = 0; j < N; j++) sum += W[rowOff + j] * w1[j];
          w2[i] = sum;
        }
        const n2 = Math.hypot(...w2);
        rho = Math.sqrt(n2);
        for (let i = 0; i < N; i++) v[i] = w2[i] / (n2 || 1);
      }
      return rho;
    }

    // Solves the linear system A x = b via Gaussian elimination with partial pivoting.
    // Used for closed-form Ridge Regression of the ESN readout W^out (Section 4).
    function solveLinearSystem(A, b, N) {
      // Gaussian elimination with partial pivoting on N x N matrix A
      const M = new Float64Array(A);
      const rhs = new Float64Array(b);
      for (let k = 0; k < N; k++) {
        let maxRow = k, maxVal = Math.abs(M[k * N + k]);
        for (let i = k + 1; i < N; i++) {
          const val = Math.abs(M[i * N + k]);
          if (val > maxVal) { maxVal = val; maxRow = i; }
        }
        if (maxRow !== k) {
          for (let j = k; j < N; j++) {
            const tmp = M[k * N + j]; M[k * N + j] = M[maxRow * N + j]; M[maxRow * N + j] = tmp;
          }
          const tmpB = rhs[k]; rhs[k] = rhs[maxRow]; rhs[maxRow] = tmpB;
        }
        const piv = M[k * N + k];
        if (Math.abs(piv) < 1e-12) continue;
        for (let i = k + 1; i < N; i++) {
          const f = M[i * N + k] / piv;
          M[i * N + k] = 0;
          for (let j = k + 1; j < N; j++) M[i * N + j] -= f * M[k * N + j];
          rhs[i] -= f * rhs[k];
        }
      }
      const x = new Float64Array(N);
      for (let i = N - 1; i >= 0; i--) {
        let sum = rhs[i];
        for (let j = i + 1; j < N; j++) sum -= M[i * N + j] * x[j];
        x[i] = sum / (M[i * N + i] || 1e-12);
      }
      return x;
    }

    // Exact symmetric eigendecomposition G = V Lambda V^T (Paper Eq. 9) using
    // cyclic Jacobi rotations. Guaranteed to converge for symmetric PSD Gramians.
    function jacobiEigenSymmetric(G, N) {
      // Exact symmetric eigendecomposition G = V Lambda V^T using Jacobi rotations
      const A = new Float64Array(G);
      const V = new Float64Array(N * N);
      for (let i = 0; i < N; i++) V[i * N + i] = 1.0;

      const maxSweeps = 35;
      for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let maxOff = 0;
        for (let p = 0; p < N - 1; p++) {
          for (let q = p + 1; q < N; q++) {
            const apq = A[p * N + q];
            const absApq = Math.abs(apq);
            if (absApq > maxOff) maxOff = absApq;
            if (absApq > 1e-10) {
              const app = A[p * N + p];
              const aqq = A[q * N + q];
              const tau = (aqq - app) / (2.0 * apq);
              const t = tau >= 0
                ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
                : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
              const c = 1.0 / Math.sqrt(1.0 + t * t);
              const s = t * c;

              A[p * N + p] = app - t * apq;
              A[q * N + q] = aqq + t * apq;
              A[p * N + q] = 0.0;
              A[q * N + p] = 0.0;

              for (let k = 0; k < N; k++) {
                if (k !== p && k !== q) {
                  const akp = A[k * N + p];
                  const akq = A[k * N + q];
                  const newAkp = c * akp - s * akq;
                  const newAkq = s * akp + c * akq;
                  A[k * N + p] = newAkp; A[p * N + k] = newAkp;
                  A[k * N + q] = newAkq; A[q * N + k] = newAkq;
                }
                const vkp = V[k * N + p];
                const vkq = V[k * N + q];
                V[k * N + p] = c * vkp - s * vkq;
                V[k * N + q] = s * vkp + c * vkq;
              }
            }
          }
        }
        if (maxOff < 1e-9) break;
      }

      // Extract & sort eigenvalues descending
      const pairs = [];
      for (let i = 0; i < N; i++) {
        pairs.push({ val: Math.max(0, A[i * N + i]), idx: i });
      }
      pairs.sort((a, b) => b.val - a.val);

      const eigenvalues = new Float64Array(N);
      const eigenvectors = new Float64Array(N * N); // column k is eigenvector k
      for (let k = 0; k < N; k++) {
        eigenvalues[k] = pairs[k].val;
        const origIdx = pairs[k].idx;
        for (let i = 0; i < N; i++) {
          eigenvectors[i * N + k] = V[i * N + origIdx];
        }
      }
      return { eigenvalues, eigenvectors };
    }

    // =========================================================================
    // 4. ECHO STATE NETWORK & EXACT DYNAMICAL MODE PRUNING (DMP) ENGINE
    // =========================================================================
    // Initializes a sparse recurrent reservoir W (N x N) scaled to target
    // spectral radius rho(W) (Echo State Property condition, Section 3) and
    // input projection matrix W^in (N x 1) scaled by input scaling gamma.
    function createReservoir(N, targetRho, inputScale, density, seed) {
      const rng = createRNG(seed);
      const W = new Float64Array(N * N);
      const Win = new Float64Array(N);

      for (let i = 0; i < N; i++) {
        Win[i] = (rng() * 2 - 1) * inputScale;
        for (let j = 0; j < N; j++) {
          if (rng() < density) {
            W[i * N + j] = rng() * 2 - 1;
          }
        }
      }
      // Rescale W so its spectral radius equals targetRho
      const curRho = estimateSpectralRadius(W, N) || 1;
      const scale = targetRho / curRho;
      for (let i = 0; i < N * N; i++) W[i] *= scale;
      return { W, Win, rho: targetRho };
    }

    // Drives the leaky ESN (Paper Eq. 1 & 2), collects pre-activations z(t)
    // (Eq. 5) and states x(t), fits linear readout W^out via Ridge Regression
    // (beta = 1e-4), and computes Test MSE, NRMSE (Eq. 20), ||W^out||_2, and MC_10.
    function runESN(W, Win, N, leakRate, dataObj, horizon, beta = 1e-4) {
      const { series, washoutLen, trainLen } = dataObj;
      const totalSteps = series.length - horizon;
      const X = new Float64Array(totalSteps * N); // Reservoir states x(t)
      const Z = new Float64Array(totalSteps * N); // Pre-activations z(t) for Eq. (5)-(6)
      const x = new Float64Array(N);

      // Step 1: Forward pass — Eq. (1): x(t+1) = (1 - a)x(t) + a * tanh(W x(t) + W^in u(t+1))
      for (let t = 0; t < totalSteps; t++) {
        const u = series[t];
        const off = t * N;
        for (let i = 0; i < N; i++) {
          let sum = Win[i] * u;
          const rowOff = i * N;
          for (let j = 0; j < N; j++) sum += W[rowOff + j] * x[j];
          Z[off + i] = sum; // Store z_i(t) for Jacobian derivative D(t) = diag(1 - tanh^2(z(t)))
          const nextX = (1 - leakRate) * x[i] + leakRate * Math.tanh(sum);
          X[off + i] = nextX;
        }
        for (let i = 0; i < N; i++) x[i] = X[off + i];
      }

      // Step 2: Closed-form Ridge Regression on post-washout training states
      //   W^out = (X X^T + beta I)^-1 X Y^T
      const trainStart = washoutLen;
      const trainEnd = washoutLen + trainLen;
      const M = N + 1; // +1 for intercept/bias term
      const XXt = new Float64Array(M * M);
      const YXt = new Float64Array(M);

      for (let t = trainStart; t < trainEnd; t++) {
        const yTarget = series[t + horizon];
        const off = t * N;
        for (let i = 0; i < N; i++) {
          const xi = X[off + i];
          YXt[i] += yTarget * xi;
          for (let j = i; j < N; j++) {
            XXt[i * M + j] += xi * X[off + j];
          }
          XXt[i * M + N] += xi;
        }
        YXt[N] += yTarget;
        XXt[N * M + N] += 1.0;
      }
      for (let i = 0; i < M; i++) {
        XXt[i * M + i] += beta;
        for (let j = i + 1; j < M; j++) XXt[j * M + i] = XXt[i * M + j];
      }

      const Wout = solveLinearSystem(XXt, YXt, M);

      // Compute Readout L2 Norm ||W^out||_2 (measures readout conditioning / overfitting)
      let woutSq = 0;
      for (let i = 0; i < N; i++) woutSq += Wout[i] * Wout[i];
      const readoutNorm = Math.sqrt(woutSq);

      // Step 3: Evaluate forecasting accuracy on held-out Test Set (Paper Eq. 20)
      const testStart = trainEnd;
      const testEnd = totalSteps;
      const nTest = testEnd - testStart;
      const preds = new Float64Array(nTest);
      const targets = new Float64Array(nTest);
      let mseSum = 0, yMean = 0;

      for (let k = 0; k < nTest; k++) {
        const t = testStart + k;
        const off = t * N;
        let yHat = Wout[N];
        for (let i = 0; i < N; i++) yHat += Wout[i] * X[off + i];
        const yTrue = series[t + horizon];
        preds[k] = yHat;
        targets[k] = yTrue;
        const err = yHat - yTrue;
        mseSum += err * err;
        yMean += yTrue;
      }
      yMean /= nTest;
      let varSum = 0;
      for (let k = 0; k < nTest; k++) {
        const d = targets[k] - yMean;
        varSum += d * d;
      }
      const mse = mseSum / nTest;
      const stdY = Math.sqrt(varSum / nTest) || 1;
      const nrmse = Math.sqrt(mse) / stdY; // Eq. (20): RMSE_h / sigma(y^(h))

      // Step 4: Short-Term Memory Capacity Proxy (MC_10 = sum_{k=1..10} R^2(u(t-k), u_hat_k(t)))
      // Measures how faithfully the reservoir retains past inputs u(t-k)
      let mcProxy = 0;
      const maxLag = 10;
      for (let lag = 1; lag <= maxLag; lag++) {
        const lagYXt = new Float64Array(M);
        for (let t = trainStart + lag; t < trainEnd; t++) {
          const uPast = series[t - lag];
          const off = t * N;
          for (let i = 0; i < N; i++) lagYXt[i] += uPast * X[off + i];
          lagYXt[N] += uPast;
        }
        const wLag = solveLinearSystem(XXt, lagYXt, M);
        let sumU = 0, sumUhat = 0, sumU2 = 0, sumUhat2 = 0, sumUUhat = 0, cnt = 0;
        for (let t = testStart; t < testEnd; t++) {
          const uPast = series[t - lag];
          const off = t * N;
          let uHat = wLag[N];
          for (let i = 0; i < N; i++) uHat += wLag[i] * X[off + i];
          sumU += uPast; sumUhat += uHat;
          sumU2 += uPast * uPast; sumUhat2 += uHat * uHat;
          sumUUhat += uPast * uHat;
          cnt++;
        }
        const cov = sumUUhat / cnt - (sumU / cnt) * (sumUhat / cnt);
        const varU = sumU2 / cnt - (sumU / cnt) * (sumU / cnt);
        const varUhat = sumUhat2 / cnt - (sumUhat / cnt) * (sumUhat / cnt);
        const r2 = (varU > 1e-12 && varUhat > 1e-12) ? (cov * cov) / (varU * varUhat) : 0;
        mcProxy += Math.min(1, Math.max(0, r2));
      }

      return { X, Z, Wout, readoutNorm, mcProxy, preds, targets, mse, nrmse, trainStart, trainEnd, testStart, testEnd };
    }

    // Computes the Trajectory-Averaged Jacobian Gramian G (Paper Eq. 4-7) and
    // spectral diagnostics: Effective Rank (Shannon entropy) & Participation Ratio.
    function computeGramianAndSpectrum(W, N, leakRate, Z, trainStart, trainEnd) {
      // Paper Eq. (4)-(7):
      //   J(t) = (1 - a)I + a * D(t) W,  where D(t) = diag(1 - tanh^2(z(t)))
      //   G = (1/T) sum_{t=1}^T J(t)^T J(t)
      // Algebraic expansion avoids O(T N^3) dense matrix multiplies while remaining exact:
      //   G = (1-a)^2 I + a(1-a)(diag(dBar)W + W^T diag(dBar)) + a^2 W^T diag(d2Bar) W
      const T = trainEnd - trainStart;
      const dBar = new Float64Array(N);
      const d2Bar = new Float64Array(N);

      for (let t = trainStart; t < trainEnd; t++) {
        const off = t * N;
        for (let i = 0; i < N; i++) {
          const th = Math.tanh(Z[off + i]);
          const fp = 1.0 - th * th; // f'(z_i(t)) = sech^2(z_i(t))
          dBar[i] += fp;
          d2Bar[i] += fp * fp;
        }
      }
      for (let i = 0; i < N; i++) {
        dBar[i] /= T;
        d2Bar[i] /= T;
      }

      const G = new Float64Array(N * N);
      const c0 = (1 - leakRate) * (1 - leakRate);
      const c1 = leakRate * (1 - leakRate);
      const c2 = leakRate * leakRate;

      for (let i = 0; i < N; i++) {
        for (let j = i; j < N; j++) {
          let sumWtD2W = 0;
          for (let k = 0; k < N; k++) {
            sumWtD2W += W[k * N + i] * d2Bar[k] * W[k * N + j];
          }
          let val = c1 * (dBar[i] * W[i * N + j] + dBar[j] * W[j * N + i]) + c2 * sumWtD2W;
          if (i === j) val += c0;
          G[i * N + j] = val;
          G[j * N + i] = val;
        }
      }

      // Paper Eq. (9)-(11): Eigendecomposition G = V Lambda V^T and normalization
      const { eigenvalues, eigenvectors } = jacobiEigenSymmetric(G, N);
      let totalEnergy = 0, sumSqEig = 0;
      for (let k = 0; k < N; k++) {
        totalEnergy += eigenvalues[k];
        sumSqEig += eigenvalues[k] * eigenvalues[k];
      }
      totalEnergy = totalEnergy || 1;

      const normEig = new Float64Array(N);
      let entropy = 0;
      for (let k = 0; k < N; k++) {
        normEig[k] = eigenvalues[k] / totalEnergy; // lambda_tilde_k (Eq. 11)
        if (normEig[k] > 1e-12) entropy -= normEig[k] * Math.log(normEig[k]);
      }

      const effRank = Math.exp(entropy); // Effective Rank = exp(H(lambda_tilde))
      const partRatio = (totalEnergy * totalEnergy) / (sumSqEig || 1); // Participation Ratio

      return { G, eigenvalues, eigenvectors, normEig, effRank, partRatio };
    }

    // Algorithm 1: Dynamical Mode Pruning (DMP) — Paper Equations (12)-(14)
    function computeDMP(W, N, leakRate, Z, trainStart, trainEnd, tau, pruneRatio) {
      const spec = computeGramianAndSpectrum(W, N, leakRate, Z, trainStart, trainEnd);
      const { G, eigenvalues, eigenvectors, normEig, effRank, partRatio } = spec;

      // Eq. (12): Find smallest r such that sum_{k=1}^r lambda_tilde_k >= tau
      const cumEnergy = new Float64Array(N);
      let r = N;
      let acc = 0;
      for (let k = 0; k < N; k++) {
        acc += normEig[k];
        cumEnergy[k] = acc;
        if (r === N && acc >= tau) r = k + 1;
      }

      // Eq. (13): Neuron Importance Score eta_i = sum_{k=1}^r lambda_tilde_k * V_{ik}^2
      const eta = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let score = 0;
        for (let k = 0; k < r; k++) {
          const vik = eigenvectors[i * N + k];
          score += normEig[k] * vik * vik;
        }
        eta[i] = score;
      }

      // Eq. (14): Select Top-N' neurons by descending eta_i
      const ranked = Array.from({ length: N }, (_, i) => ({ idx: i, score: eta[i] }));
      ranked.sort((a, b) => b.score - a.score);

      const nRet = Math.max(4, Math.round(N * (1 - pruneRatio)));
      const keptSet = new Set(ranked.slice(0, nRet).map(o => o.idx));
      const keptIndices = ranked.slice(0, nRet).map(o => o.idx).sort((a, b) => a - b);
      const prunedIndices = ranked.slice(nRet).map(o => o.idx).sort((a, b) => a - b);
      const cutoffEta = ranked[nRet - 1].score;

      return { G, eigenvalues, normEig, cumEnergy, r, eta, ranked, nRet, keptSet, keptIndices, prunedIndices, cutoffEta, effRank, partRatio };
    }

    // Paper Eq. (15)-(18): Extract principal submatrix W_I = W[I, I] and W^in_I = W^in[I, :]
    // Optionally apply post-pruning spectral-radius rescaling (DMP + rho, Eq. 18).
    function extractSubReservoir(W, Win, N, keptIndices, targetRho, doRescale) {
      const Np = keptIndices.length;
      const Wp = new Float64Array(Np * Np);
      const Winp = new Float64Array(Np);
      for (let i = 0; i < Np; i++) {
        const origI = keptIndices[i];
        Winp[i] = Win[origI];
        for (let j = 0; j < Np; j++) {
          Wp[i * Np + j] = W[origI * N + keptIndices[j]];
        }
      }
      let effRho = estimateSpectralRadius(Wp, Np);
      if (doRescale && effRho > 1e-8) {
        const scale = targetRho / effRho;
        for (let i = 0; i < Np * Np; i++) Wp[i] *= scale;
        effRho = targetRho;
      }
      return { Wp, Winp, Np, effRho };
    }

// Browser extension: chronological target split and vector readout.
function dataset(c){
 if(!["mackey","lorenz"].includes(c.dataset))throw Error("Only Mackey–Glass and Lorenz 63 are supported.");
 let rows=[],q=[1,1,1],dt=.01, f;
 if(c.dataset==='lorenz') f=([x,y,z])=>[10*(y-x),x*(28-z)-y,x*y-8*z/3];
 if(c.dataset==='rossler') f=([x,y,z])=>[-y-z,x+.2*y,.2+z*(x-5.7)];
 if(f){let add=(x,k,h)=>x.map((v,i)=>v+h*k[i]);for(let t=0;t<2500+c.length*5;t++){let k1=f(q),k2=f(add(q,k1,dt/2)),k3=f(add(q,k2,dt/2)),k4=f(add(q,k3,dt));q=q.map((v,i)=>v+dt*(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6);if(t>=2500&&(t-2500)%5===0)rows.push(q.slice());}}
 else if(c.dataset==='henon'){let x=.1,y=.1;for(let t=0;t<500+c.length;t++){[x,y]=[1-1.4*x*x+y,.3*x];if(t>=500)rows.push([x,y]);}}
 else if(c.dataset==='logistic'){let x=.231;for(let t=0;t<500+c.length;t++){x=3.99*x*(1-x);if(t>=500)rows.push([x]);}}
 else if(c.mode==='multi'){
  // Mackey–Glass is a scalar system, so its multivariate form is the delay embedding
  // [x(t), x(t−15), x(t−30)]. Starting 30 samples earlier keeps channel 1 identical to the univariate series.
  let lag=15,s=generateTimeSeries(c.dataset,c.length+2*lag,400-2*lag).series;
  for(let t=2*lag;t<s.length;t++)rows.push([s[t],s[t-lag],s[t-2*lag]]);
 }
 else {let a=generateTimeSeries(c.dataset,c.length);rows=Array.from(a.series,x=>[x]);}
 if(c.mode==='uni')rows=rows.map(r=>[r[0]]);
 let L=rows.length,p=rows[0].length,w=Math.floor(.1*L),b=Math.floor(.8*L);for(let j=0;j<p;j++){let lo=Infinity,hi=-Infinity;for(let t=0;t<b;t++){lo=Math.min(lo,rows[t][j]);hi=Math.max(hi,rows[t][j]);}for(let t=0;t<L;t++)rows[t][j]=2*(rows[t][j]-lo)/(hi-lo||1)-1;}
 return {rows,p,L,w,b};
}
function make(c,p,seed,N=c.N){let r=createReservoir(N,c.rho,c.gamma,c.density,seed),rng=createRNG(seed+731),Win=Float64Array.from({length:N*p},()=> (2*rng()-1)*c.gamma);return {W:r.W,Win,N,rho:estimateSpectralRadius(r.W,N)};}
function sub(m,ids,p,rescale,c){let N=ids.length,W=new Float64Array(N*N),Win=new Float64Array(N*p);ids.forEach((i,a)=>{ids.forEach((j,b)=>W[a*N+b]=m.W[i*m.N+j]);for(let k=0;k<p;k++)Win[a*p+k]=m.Win[i*p+k];});let rho=estimateSpectralRadius(W,N);if(rescale&&rho>1e-10){let s=c.rho/rho;W=W.map(v=>v*s);rho=estimateSpectralRadius(W,N);}return {W,Win,N,rho};}
function fit(m,d,c){let {N,W,Win}=m,{rows,p,L,w,b}=d,h=c.h,T=L-h,X=new Float64Array(T*N),Z=new Float64Array(T*N),x=new Float64Array(N),a=c.a;let start=performance.now();for(let t=0;t<T;t++){for(let i=0;i<N;i++){let z=0;for(let k=0;k<p;k++)z+=Win[i*p+k]*rows[t][k];for(let j=0;j<N;j++)z+=W[i*N+j]*x[j];Z[t*N+i]=z;X[t*N+i]=(1-a)*x[i]+a*Math.tanh(z);}x.set(X.subarray(t*N,(t+1)*N));}let driveMs=performance.now()-start,M=N+1,A=new Float64Array(M*M),B=Array.from({length:p},()=>new Float64Array(M));let end=b-h;for(let t=w;t<end;t++){let v=i=>i===N?1:X[t*N+i];for(let i=0;i<M;i++){let xi=v(i);for(let j=i;j<M;j++)A[i*M+j]+=xi*v(j);for(let k=0;k<p;k++)B[k][i]+=xi*rows[t+h][k];}}for(let i=0;i<M;i++){A[i*M+i]+=c.beta;for(let j=i+1;j<M;j++)A[j*M+i]=A[i*M+j];}let out=B.map(v=>solveLinearSystem(A,v,M)),pred=Array.from({length:p},()=>[]),truth=Array.from({length:p},()=>[]),mse=[],nrmse=[];for(let t=b-h;t<T;t++){for(let k=0;k<p;k++){let y=out[k][N];for(let i=0;i<N;i++)y+=out[k][i]*X[t*N+i];pred[k].push(y);truth[k].push(rows[t+h][k]);}}for(let k=0;k<p;k++){let mu=mean(truth[k]),e=mean(truth[k].map((v,i)=>(v-pred[k][i])**2)),sd=Math.sqrt(mean(truth[k].map(v=>(v-mu)**2)));mse.push(e);nrmse.push(sd>1e-12?Math.sqrt(e)/sd:NaN);}return {X,Z,pred,truth,mse:mean(mse),nrmse:mean(nrmse),channels:nrmse,driveMs,T,end,out};}
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
function trial(c,d,seed,detail=false){let m=make(c,d.p,seed),full=fit(m,d,c),start=performance.now(),g=computeDMP(m.W,m.N,c.a,full.Z,d.w,full.end,c.tau,c.prune),offline=performance.now()-start,n=g.nRet,ids=Array.from({length:m.N},(_,i)=>i),rng=createRNG(seed+999);for(let i=ids.length-1;i>0;i--){let j=Math.floor(rng()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}let random=ids.slice(0,n).sort((a,b)=>a-b),models={Full:m,Fresh:make(c,d.p,seed+19001,n),Random:sub(m,random,d.p,false,c),'Random+ρ':sub(m,random,d.p,true,c),DMP:sub(m,g.keptIndices,d.p,false,c),'DMP+ρ':sub(m,g.keptIndices,d.p,true,c)};let rank=score=>Array.from({length:m.N},(_,i)=>i).sort((i,j)=>score[j]-score[i]).slice(0,n).sort((i,j)=>i-j);let variance=ids.slice().sort((a,b)=>a-b).map(i=>{let v=[];for(let t=d.w;t<full.end;t++)v.push(full.X[t*m.N+i]);let mu=mean(v);return mean(v.map(x=>(x-mu)**2));});let magnitude=variance.map((_,i)=>{let sum=0;for(let j=0;j<m.N;j++)sum+=Math.abs(m.W[i*m.N+j])+Math.abs(m.W[j*m.N+i]);return sum;});let col=variance.map((_,i)=>g.G[i*m.N+i]);for(let [name,score] of [['Magnitude',magnitude],['Variance',variance],['Jacobian energy',col]])models[name]=sub(m,rank(score),d.p,false,c);let runs={Full:full};for(let name of Object.keys(models))if(name!=='Full')runs[name]=fit(models[name],d,c);let metrics=Object.entries(runs).map(([name,r])=>({name,nrmse:r.nrmse,mse:r.mse,channels:r.channels,N:models[name].N,rho:models[name].rho,nnz:models[name].W.reduce((a,v)=>a+(v!==0),0)}));return detail?{metrics,models,runs,g,variance,magnitude,col,offline,post:Object.fromEntries(['DMP','Random'].map(name=>{let mm=models[name],rr=runs[name];return [name,computeGramianAndSpectrum(mm.W,mm.N,c.a,rr.Z,d.w,rr.end)];}))}: {metrics};}
