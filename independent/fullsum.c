/* Claude's screened finite-box test of Theorem E.
   Run via fullsum.py.  Each worker enumerates 1, 2 or 3 particle-hole
   pairs. The Python and C energy screens use the linearized energy.
   For retained candidates we solve the Bethe equations and use the exact
   energy in the window and phase. All arithmetic here is floating point. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#undef I
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define MX 128
#define ML (46 * MX)
#define MT 256

static int N;
static double Lx;
static double lam[MX], E0, xil[MX], Gl;

/* Log absolute determinant by pivoted elimination. */
static double lu(double *A, int n) {
    double s = 0;
    for (int k = 0; k < n; k++) {
        int p = k;
        double m = fabs(A[k*n+k]);
        for (int i = k+1; i < n; i++) {
            if (fabs(A[i*n+k]) > m) {
                m = fabs(A[i*n+k]);
                p = i;
            }
        }
        if (m == 0) return -INFINITY;
        if (p != k) {
            for (int j = k; j < n; j++) {
                double t = A[k*n+j];
                A[k*n+j] = A[p*n+j];
                A[p*n+j] = t;
            }
        }
        s += log(m);
        double iv = 1/A[k*n+k];
        for (int i = k+1; i < n; i++) {
            double f = A[i*n+k]*iv;
            if (f != 0)
                for (int j = k+1; j < n; j++) A[i*n+j] -= f*A[k*n+j];
        }
    }
    return s;
}

static void chol_solve(double *A, double *b, int n) {
    for (int j = 0; j < n; j++) {
        double *Aj = A+j*n, s = Aj[j];
        for (int k = 0; k < j; k++) s -= Aj[k]*Aj[k];
        Aj[j] = sqrt(s);
        double iv = 1/Aj[j];
        for (int i = j+1; i < n; i++) {
            double *Ai = A+i*n, t = Ai[j];
            for (int k = 0; k < j; k++) t -= Ai[k]*Aj[k];
            Ai[j] = t*iv;
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) b[i] -= A[i*n+j]*b[j];
        b[i] /= A[i*n+i];
    }
    for (int i = n-1; i >= 0; i--) {
        for (int j = i+1; j < n; j++) b[i] -= A[j*n+i]*b[j];
        b[i] /= A[i*n+i];
    }
}

/* Newton iteration with the positive Bethe Jacobian. */
static int bethe(const double *I, double *z) {
    static double A[MX*MX], r[MX];
    for (int it = 0; it < 40; it++) {
        double mr = 0;
        for (int i = 0; i < N; i++) {
            double s = Lx*z[i]-2*M_PI*I[i], dg = Lx;
            for (int j = 0; j < N; j++) {
                double d = z[i]-z[j];
                s += 2*atan(d);
                double K = 2/(1+d*d);
                dg += K;
                A[i*N+j] = -K;
            }
            A[i*N+i] += dg;
            if (!isfinite(s)) return 1;
            r[i] = s;
            if (fabs(s) > mr) mr = fabs(s);
        }
        if (mr < 1e-9) return 0;
        chol_solve(A,r,N);
        for (int i = 0; i < N; i++) z[i] -= r[i];
    }
    return 1;
}

static double xip(const double *z, double v) {
    double s = Lx;
    for (int j = 0; j < N; j++) {
        double d = v-z[j];
        s += 2/(1+d*d);
    }
    return s/(2*M_PI*N);
}

static double gau(const double *z, const double *xp) {
    static double A[MX*MX];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double d = z[i]-z[j];
            A[i*N+j] = (i==j)-2/(1+d*d)/(2*M_PI*N*xp[j]);
        }
    }
    return lu(A,N);
}

/* At a near coincidence use the secant of pi*N*xi_nu, whose increment
   is pi*(label_l - (j+1) + g_j). This also gives its derivative at D=0. */
static double near_ratio(const double *nu, double v, double D, int offset) {
    double slope = Lx/2;
    for (int i = 0; i < N; i++) {
        double a = v-nu[i];
        slope += D == 0 ? 1/(1+a*a) : atan2(D, 1+a*(a+D))/D;
    }
    double angle = slope*D;
    return (offset % 2 ? -1 : 1)*slope*(angle == 0 ? 1 : sin(angle)/angle);
}

/* Squared density matrix element. The two work matrices are separate. */
static double weight(const double *nu, const int *labels) {
    static double A[MX*MX], xv[MX], x[MX];
    double ex = 0, pr = 0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double a = lam[i]-lam[j], b = nu[i]-nu[j], c = lam[i]-nu[j];
            ex += log1p(a*a)+log1p(b*b)-2*log1p(c*c);
        }
    }
    for (int j = 0; j < N; j++) {
        xv[j] = xip(nu,nu[j]);
        x[j] = xip(nu,lam[j]);
        pr += log(x[j]/xil[j]);
    }
    for (int j = 0; j < N; j++) {
        double g = 0, lm = 0;
        for (int i = 0; i < N; i++) {
            double a = lam[j]-lam[i], b = lam[j]-nu[i];
            g += atan(a)-atan(b);
            lm += .5*(log1p(b*b)-log1p(a*a));
        }
        double M = exp(lm), S = sin(g), C = cos(g);
        for (int l = 0; l < N; l++) {
            double D = nu[l]-lam[j];
            double sd = fabs(D) < 1e-8 ? near_ratio(nu,lam[j],D,labels[l]-j-1) : S/D;
            A[j*N+l] = ((sd-C)/(1+D*D)+.5/M)/(M_PI*N*sqrt(x[j]*xv[l]));
        }
    }
    double Gn = gau(nu,xv);
    return exp(-.5*ex-Gl-Gn+pr+2*lu(A,N));
}

static double bump(double x) {
    x = fabs(x);
    if (x <= .35) return 1;
    if (x >= 1) return 0;
    double y = (x-.35)/.65, a = exp(-1/(1-y)), b = exp(-1/y);
    return a/(a+b);
}

/* Increasing combinations in the same order as the nested loops. */
static int advance(int *index, int length, int bound) {
    for (int i = length-1; i >= 0; i--) {
        if (index[i] >= bound-length+i) continue;
        index[i]++;
        for (int j = i+1; j < length; j++) index[j] = index[j-1]+1;
        return 1;
    }
    return 0;
}

static int read_double(double *v) {
    return scanf("%lf",v) == 1 && isfinite(*v);
}

int main(void) {
    double pt, u, B, dp, de;
    int part, np, maxph, nl;
    if (scanf("%d",&N) != 1 || N < 2 || N > MX ||
        !read_double(&Lx) || !read_double(&pt) || !read_double(&u) ||
        !read_double(&B) || !read_double(&dp) || !read_double(&de) ||
        Lx <= 0 || pt <= 0 || u <= 0 || dp <= 0 || de <= 0 ||
        scanf("%d %d %d %d",&part,&np,&maxph,&nl) != 4 ||
        np <= 0 || part < 0 || part >= np || maxph < 1 || maxph > 3 ||
        maxph > N || nl < N || nl > 46*N) return 1;

    int pl[ML], previous = -6*N-1, m = 0, inside = 0;
    double pe[ML], eh[MX];
    for (int i = 0; i < nl; i++) {
        int label;
        double e;
        if (scanf("%d",&label) != 1 || !read_double(&e) ||
            label <= previous || label >= 40*N) return 1;
        previous = label;
        if (label >= 1 && label <= N) {
            eh[label-1] = -e;
            inside++;
        } else {
            pl[m] = label;
            pe[m++] = e;
        }
    }
    int nt;
    double T[MT];
    if (inside != N || scanf("%d",&nt) != 1 || nt <= 0 || nt > MT) return 1;
    for (int i = 0; i < nt; i++)
        if (!read_double(T+i) || T[i] <= 0) return 1;

    double complex J[3*MT] = {0};
    double h = 2*M_PI/Lx, I0[MX];
    long cnt[4] = {0};
    double mass[4] = {0}, derr = 0;
    for (int i = 0; i < N; i++) {
        I0[i] = i-(N-1)/2.;
        lam[i] = I0[i]*h*.6;
    }
    if (bethe(I0,lam)) return 2;
    E0 = 0;
    for (int i = 0; i < N; i++) {
        E0 += lam[i]*lam[i]/2;
        xil[i] = xip(lam,lam[i]);
    }
    Gl = gau(lam,xil);
    if (!isfinite(Gl) || !isfinite(E0)) return 3;

    double Emax = u*(pt+dp)-B+1.3*de;
    if (!isfinite(Emax)) return 3;
    long long tick = 0;
    for (int ph = 1; ph <= maxph && ph <= m; ph++) {
        int q[3] = {0,1,2};
        do {
            double ep = 0;
            int sp = 0;
            for (int k = 0; k < ph; k++) {
                ep += pe[q[k]];
                sp += pl[q[k]];
            }
            if (ep > Emax) continue;
            int hh[3] = {0,1,2};
            do {
                double en = ep;
                int s = sp;
                for (int k = 0; k < ph; k++) {
                    en += eh[hh[k]];
                    s -= hh[k]+1;
                }
                double p = h*s;
                if (fabs(p-pt) >= dp) continue;
                double D0 = en-u*p+B;
                if (fabs(D0) >= 1.15*de) continue;
                if (tick++ % np != part) continue;

                int labels[MX], n = 0;
                for (int i = 0; i < N; i++) {
                    int skip = 0;
                    for (int k = 0; k < ph; k++) skip |= (hh[k] == i);
                    if (!skip) labels[n++] = i+1;
                }
                for (int k = 0; k < ph; k++) labels[n++] = pl[q[k]];
                for (int i = 1; i < N; i++) {
                    int t = labels[i], j = i-1;
                    while (j >= 0 && labels[j] > t) {
                        labels[j+1] = labels[j];
                        j--;
                    }
                    labels[j+1] = t;
                }
                double I[MX], nu[MX];
                for (int i = 0; i < N; i++) {
                    I[i] = labels[i]-(N+1)/2.;
                    nu[i] = lam[i]+(I[i]-I0[i])*h*.9;
                }
                if (bethe(I,nu)) {
                    fprintf(stderr,"Bethe iteration failed at %d pairs.\n",ph);
                    return 2;
                }
                double en2 = -E0;
                for (int i = 0; i < N; i++) en2 += nu[i]*nu[i]/2;
                double D = en2-u*p+B;
                if (!isfinite(D)) return 3;
                if (fabs(D-D0) > derr) derr = fabs(D-D0);
                double w = 2*M_PI*bump((p-pt)/dp)*bump(D/de);
                if (w == 0) continue;
                w *= weight(nu,labels);
                if (!isfinite(w)) return 3;
                cnt[ph]++;
                mass[ph] += w;
                for (int i = 0; i < nt; i++)
                    J[(ph-1)*nt+i] += w*cexp(-1.0*_Complex_I*T[i]*D);
            } while (advance(hh,ph,N));
        } while (advance(q,ph,m));
    }
    for (int i = 1; i <= 3; i++)
        if (!isfinite(mass[i])) return 3;
    fprintf(stderr,"part %d counts %ld %ld %ld mass %g %g %g bad 0 maxdE %g\n",
            part,cnt[1],cnt[2],cnt[3],mass[1],mass[2],mass[3],derr);
    for (int i = 0; i < 3*nt; i++) {
        if (!isfinite(creal(J[i])) || !isfinite(cimag(J[i]))) return 3;
        printf("%.12g %.12g\n",creal(J[i]),cimag(J[i]));
    }
    return 0;
}
