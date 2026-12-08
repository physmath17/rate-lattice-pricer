# Term-Structure Lattice Pricer

Two interactive [Streamlit](https://streamlit.io) dashboards share one **binomial short-rate lattice** engine: `app.py` prices default-free instruments, and `credit_app.py` adds default risk (hazard-rate calibration, defaultable bonds, CDS). The first dashboard builds the lattice from an interest-rate term structure and prices, by backward induction under the risk-neutral measure $\mathbb{Q}$:

| Instrument | Variants |
|---|---|
| Zero-coupon bond | price lattice, yield, discount factor |
| Coupon bond | price lattice (cum- or ex-coupon), yield to maturity |
| Option on a (coupon) bond | call / put, European / American |
| Forward on a bond | fair forward price and contract-value lattice |
| Futures on a bond | marked-to-market futures price lattice |
| Caplet / floorlet | value lattice up to the reset date, plus the equivalent put/call on a one-period zero |
| Interest-rate swap | payer / receiver, any fixed rate (or par) |
| Swaption | payer / receiver, European / American |

Only the lattice of the selected instrument is displayed at a time. Inputs are remembered per instrument, and prices and lattice values are shown to five decimals (the short-rate lattice, in %, to three). Every lattice (including the short-rate lattice) is drawn as an interactive plot: one circle per node, coloured by value, with the node's value shown on hover.

## Quick start

```bash
git clone https://github.com/physmath17/rate-lattice-pricer.git
cd rate-lattice-pricer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # default-free instruments
streamlit run credit_app.py   # credit risk: hazard calibration, defaultable bonds, CDS
```

Run the two Streamlit commands in separate terminals, or stop the first app before starting the second. Run the complete test suite with `pip install -r requirements-dev.txt && python -m pytest -v`.

## Using the dashboard

1. **Lattice set-up (sidebar).** Choose the period length $\Delta t$, number of periods $N$ and risk-neutral up-probability $q$. Pick how to specify the term structure:
   * *Zero curve*: edit the spot rates in the table (and set $\sigma$); a Black–Derman–Toy (BDT) lattice is calibrated to reprice the curve exactly.
   * *Today's rate + up/down factors*: enter $r_0$, $u$ and $d$; the short-rate lattice is generated and the term structure it implies is computed (nothing is fitted to a market curve).
   * *Short-rate lattice (manual)*: the empty lattice is created for you; type the short rate $r_{i,j}$ into every node. The term structure implied by your lattice is shown in the expander below.
2. **Instrument.** Select an instrument, enter its parameters (face value, coupon, maturity, strike, expiry, notional, fixed rate, ...) and read the price and its lattice. Hover over any circle to read its value; nodes flagged for optimal exercise of American products (including in-the-money expiry nodes) get a highlighted ring (and a `*` in the tree/table views). Lattices can also be shown as a text tree or a table and downloaded as CSV.

All maturities and expiries are entered in **periods** (the dashboard shows the equivalent in years). The swap has a *start* input (0 for a spot-starting swap; a larger value gives a forward-starting swap, with floating rates set from that date and paid in arrears).

### The credit-risk dashboard (`credit_app.py`)

It reuses the same lattice set-up (sections 1-2) and adds:

* **Credit curve (sidebar + section 3).** Hazard source: *Manual hazard model* (constant per-period hazard, a term structure $h_i$, or a state-dependent table pre-filled with $x\,y^{\,j-i/2}$ that can be overwritten node by node) or *Calibrated to market bonds*.
* **Multi-bond calibration.** Enter a table of defaultable coupon bonds (face, annual coupon, maturity, recovery, market price). The app fits a state-independent hazard curve by least squares on the closed-form bond prices, with options: one hazard per period or flat between bond maturities (the classical bootstrap grid), *non-decreasing hazards*, and a *smoothness penalty* $\lambda$ on first or second differences (to choose one curve among the many exact fits). It reports Sum Error (sum of squared price residuals, excluding the penalty), RMSE, the estimated number of locally unidentified directions (non-uniqueness), a **market versus model price** table (model prices come from the lattice pricer itself), the hazard and survival tables, optional plots and a CSV download.
* **Pricing with the curve.** The calibrated (or manual) hazard curve feeds the defaultable zero-coupon bond, defaultable coupon bond and CDS pricers directly; hazards after the longest bond maturity are held flat.

## Model and formulas

### Lattice

Node $(i,j)$ is time $t_i = i\,\Delta t$ after $j$ up-moves ($0\le j\le i$). The short rate $r_{i,j}$ is set at $t_i$ and applies over $[t_i,t_{i+1}]$ with simple per-period compounding, so the one-period discount factor is

$$
d_{i,j}=\frac{1}{1+r_{i,j}\,\Delta t}.
$$

From $(i,j)$ the lattice moves to $(i+1,j+1)$ with probability $q$ and to $(i+1,j)$ with probability $1-q$.

### Term structure and calibration

Spot rates $s_k$ (periodic compounding every $\Delta t$) give discount factors

$$
P(0,t_k)=\bigl(1+s_k\,\Delta t\bigr)^{-k}.
$$

The BDT lattice has

$$
r_{i,j}=a_i\,e^{\sigma\sqrt{\Delta t}\,(2j-i)},
$$

where the level $a_i$ is solved period by period (Brent's method) so the lattice reprices the curve. With Arrow–Debreu state prices

$$
Q_{0,0}=1,\qquad
Q_{i+1,j}=q\,Q_{i,j-1}\,d_{i,j-1}+(1-q)\,Q_{i,j}\,d_{i,j},
$$

the calibration condition and the lattice-implied discount factors are

$$
P(0,t_{i+1})=\sum_{j=0}^{i}Q_{i,j}\,d_{i,j},\qquad P(0,t_i)=\sum_{j=0}^{i}Q_{i,j}.
$$

A curve that implies a negative forward rate cannot be matched by a positive-rate BDT lattice; the app reports this and you can use the manual lattice instead.

### Volatility specifications for the BDT lattice

The lattice is $r_{i,j}=a_i\,e^{\sigma_i\sqrt{\Delta t}\,(2j-i)}$, which can also be written $\tilde a_i\,e^{b_i j}$ with $b_i=2\sigma_i\sqrt{\Delta t}$ and $\tilde a_i=a_i\,e^{-\sigma_i\sqrt{\Delta t}\,i}$. The sidebar offers three ways to set the volatility; in all of them $a_i$ is solved so the lattice reprices the zero curve:

1. **Constant $\sigma$** (default): $b_i=2\sigma\sqrt{\Delta t}$ for every $i$. With $\Delta t=1$ this is $b=2\sigma$.
2. **Short-rate volatility term structure $\sigma_i$**: you type $\sigma_i$ per step; $a_i$ is a one-dimensional root-find per step.
3. **Yield-volatility curve**: you type the yield volatility of each maturity $m=2,\dots,N$, defined as in Black–Derman–Toy by $\sigma^{y}_m=\dfrac{\ln(y_u/y_d)}{2\sqrt{\Delta t}}$, where $y_u,y_d$ are the $(m-1)$-period yields at time 1. For each step both $a_i$ and $b_i$ are solved (the inner solve for $a_i$ reprices $P(0,t_{i+1})$, the outer solve on $\sigma_i$ matches $\sigma^y_{i+1}$).

The term-structure table shows the lattice's short-rate vols and yield vols, so you can see what a constant $\sigma$ implies for yield vols.

### Generated lattice: today's rate and up/down factors

With constant multiplicative factors $u>d>0$ the short rate at node $(i,j)$ is

$$
r_{i,j}=r_0\,u^{\,j}\,d^{\,i-j},
$$

which recombines because an up-move followed by a down-move equals a down-move followed by an up-move. The term structure is then an output of the model:

$$
P(0,t_i)=\sum_{j=0}^{i-1}Q_{i-1,j}\,d_{i-1,j}=\sum_{j=0}^{i}Q_{i,j},\qquad
s_i=\frac{P(0,t_i)^{-1/i}-1}{\Delta t}.
$$

Choosing $u=e^{\sigma\sqrt{\Delta t}}$ and $d=e^{-\sigma\sqrt{\Delta t}}$ gives the BDT shape without the time-dependent drift $a_i$, so this mode is a Rendleman–Bartter-type lattice. It is arbitrage-free inside the model for any $0<q<1$, but it will generally **not** reproduce today's market zero curve. Use the BDT mode when the instrument must be consistent with observed bond prices.

### Risk-neutral valuation

A claim paying $X_{T,j}$ at $T$ with no early exercise is rolled back with

$$
V_{i,j}=d_{i,j}\bigl[q\,V_{i+1,j+1}+(1-q)\,V_{i+1,j}\bigr],\qquad V_{T,j}=X_{T,j}.
$$

### Bond

With face value $F$, annual coupon rate $c$ and maturity $T_B$, the coupon per period is $C=F\,c\,\Delta t$. The cum-coupon and ex-coupon prices satisfy

$$
B^{\text{ex}}_{i,j}=d_{i,j}\bigl[q\,B^{\text{cum}}_{i+1,j+1}+(1-q)\,B^{\text{cum}}_{i+1,j}\bigr],\qquad
B^{\text{cum}}_{i,j}=B^{\text{ex}}_{i,j}+C\ (i\ge1),
$$

with $B^{\text{cum}}_{T_B,j}=F+C$ and $B^{\text{ex}}_{T_B,j}=0$. Hence $B_0=C\sum_{k=1}^{T_B}P(0,t_k)+F\,P(0,t_{T_B})$.
Derivatives on the bond reference either $B^{\text{ex}}$ (default) or $B^{\text{cum}}$; this is selectable in the app.

### Options on a bond

With strike $K$ and expiry $T$ ($1\le T<T_B$) the exercise values are $\max(B_{i,j}-K,0)$ for a call and $\max(K-B_{i,j},0)$ for a put.

$$
\text{European: } V_{T,j}=\text{payoff}_{T,j},\ \text{then roll back as above.}
$$

$$
\text{American: } V_{i,j}=\max\Bigl(\text{payoff}_{i,j},\ d_{i,j}\bigl[q\,V_{i+1,j+1}+(1-q)\,V_{i+1,j}\bigr]\Bigr).
$$

European put–call parity (checked in the tests):

$$
c-p=\mathrm{PV}_0\!\bigl(B_T\bigr)-K\,P(0,t_T).
$$

### Forward

The fair forward price for delivery of the bond at $T$ is

$$
f_0=\frac{\mathrm{PV}_0(B_T)}{P(0,t_T)},
$$

where $\mathrm{PV}_0(B_T)$ is the lattice value of a claim paying $B_T$ at $T$. The same ratio at every node gives the **forward price lattice** $f_{i,j}=\mathrm{PV}_{i,j}(B_T)/P(i,j;T)$ with $f_{T,j}=B_{T,j}$. For delivery price $K$ the value of the long forward is rolled back from $V_{T,j}=B_{T,j}-K$, and equals $0$ at $K=f_0$. For an ex-coupon underlying,

$$
f_0=\frac{B_0-C\sum_{k=1}^{T}P(0,t_k)}{P(0,t_T)}.
$$

### Futures

Futures are marked to market at each lattice date, so the futures price is a martingale under $\mathbb{Q}$ and is **not** discounted:

$$
F_{T,j}=B_{T,j},\qquad F_{i,j}=q\,F_{i+1,j+1}+(1-q)\,F_{i+1,j}.
$$

The futures–forward difference reflects the covariance between the bond price and the rolled-over discount factor. It is exactly zero when the short-rate lattice is deterministic.

### Swap

The floating leg pays the short rate set in advance, $N\,r_{i,j}\Delta t$ at $t_{i+1}$; the fixed leg pays $N K\,\Delta t$. For the **payer** swap (pay fixed, receive floating), with notional $N$, fixed rate $K$ and start $s$ (floating rates are set and paid only for $i\ge s$; $s=0$ for a spot-starting swap):

$$
S_{i,j}=d_{i,j}\Bigl[N\,(r_{i,j}-K)\,\Delta t\,\mathbf 1_{i\ge s}+q\,S_{i+1,j+1}+(1-q)\,S_{i+1,j}\Bigr],\qquad S_{T_S,j}=0.
$$

The receiver swap is $-S$. The par swap rate and the forward swap rate starting at $T_0$ are

$$
K_{\text{par}}=\frac{P(0,t_{T_0})-P(0,t_{T_S})}{\Delta t\sum_{k=T_0+1}^{T_S}P(0,t_k)}.
$$

### Swaption

The swaption gives the right to enter the swap (remaining payments, same end date $T_S$ and fixed rate $K$) at expiry $T_0<T_S$.

$$
V_{T_0,j}=\max(S_{T_0,j},0)\quad\text{(both styles)}.
$$

$$
\text{American: } V_{i,j}=\max\Bigl(S_{i,j},\ d_{i,j}\bigl[q\,V_{i+1,j+1}+(1-q)\,V_{i+1,j}\bigr]\Bigr)\ \text{ for } i<T_0.
$$

Here $S$ denotes the underlying payer or receiver swap value, as appropriate. European swaptions use ordinary discounted rollback from expiry.

Payer–receiver parity for European swaptions (checked in the tests):

$$
V^{\text{payer}}_0-V^{\text{receiver}}_0=N\Bigl[P(0,t_{T_0})-P(0,t_{T_S})-K\,\Delta t\sum_{k=T_0+1}^{T_S}P(0,t_k)\Bigr].
$$

### Caplet and floorlet

For reset period $i$, strike $K$ and notional $L$, the caplet pays $L\Delta t\max(r_{i,j}-K,0)$ at $t_{i+1}$; the floorlet pays $L\Delta t\max(K-r_{i,j},0)$. Discount this payment by $d_{i,j}$ at the reset node, then roll back to time zero. The equivalent one-period zero-coupon bond option has strike $1/(1+K\Delta t)$ and multiplier $L(1+K\Delta t)$, provided $1+K\Delta t>0$. A caplet corresponds to a put and a floorlet to a call.

## Credit risk (hazard-rate layer)

The credit dashboard (`credit_app.py`) adds a hazard lattice $h_{i,j}$ on top of the short-rate lattice; with $h=0$ defaultable bonds reduce to default-free bonds and CDS protection has zero value. Nodes are split into $(i,j,0)$ (alive) and $(i,j,1)$ (defaulted, absorbing). The transition probabilities from an alive node are:

$$
\mathbb{Q}\big((i{+}1,s,1)\mid(i,j,0)\big)=q_{u/d}\,h_{i,j},\qquad
\mathbb{Q}\big((i{+}1,s,0)\mid(i,j,0)\big)=q_{u/d}\,(1-h_{i,j}).
$$

* $h_{i,j}$ is a per-period conditional default probability, not an annualised continuous-time intensity; it can be constant, a term structure $h_i$ (default independent of rates) or fully state-dependent.
* Recovery $R$ (one sidebar input shared by bonds and CDS, default 20%) is a fraction of face value or notional, paid at the end of the period in which default occurs for bonds; CDS protection pays the loss fraction $1-R$ of notional. Nothing is paid afterwards.
* The default-free dashboard does not use $h$. The credit dashboard uses it to price defaultable bonds and CDS. At zero hazard, defaultable bond prices reduce to default-free bond prices and CDS protection values and par spreads are zero.

For state-independent hazards, define survival probabilities $G_0=1$, $G_k=\prod_{\ell=0}^{k-1}(1-h_\ell)$ and discount factors $P_k=P(0,t_k)$. All sums below run from $k=1$ to maturity $T$. 

**Defaultable bond** (cum-coupon, $C=F\,c\,\Delta t$): $B_{T,j}=F+C$ and, for $i<T$,
$B_{i,j}=C\,\mathbf{1}_{i\ge1}+d_{i,j}\big[(1-h_{i,j})(qB_{i+1,j+1}+(1-q)B_{i+1,j})+h_{i,j}RF\big]$. No coupon is paid at time zero or upon default. For state-independent $h$ the time-zero price equals $C\sum_k G_kP(0,t_k)+FG_TP_T+RF\sum_k\big(G_{k-1}-G_k\big)P(0,t_k)$.

**CDS** (premium every period, $\delta=\Delta t$, accrued $\delta/2$ in the default period): value to the buyer
$V_{i,j}=d_{i,j}\big[(1-h_{i,j})(qV_{i+1,j+1}+(1-q)V_{i+1,j}-\delta SN)+h_{i,j}((1-R)N-\tfrac{\delta}{2}SN)\big]$, with par spread = protection leg ÷ risky annuity (both per unit notional). At maturity the remaining CDS value is zero. A positive contractual premium can still give a negative buyer value when hazard is zero. For state-independent $h$ it equals the closed form $\dfrac{(1-R)\sum_k (G_{k-1}-G_k)P_k}{\frac{\delta}{2}\sum_k (G_{k-1}+G_k)P_k}$, exactly $(1-R)h/(\delta(1-h/2))$ for constant $h$ and zero rates.

## Project layout

```
app.py                       Dashboard: default-free instruments
credit_app.py                Dashboard: hazard calibration, defaultable bonds, CDS
lattice_pricer/core.py       Lattice, BDT calibration, pricing functions (no UI code)
lattice_pricer/credit.py     Hazard lattice, defaultable bonds, CDS, hazard calibration (no UI code)
lattice_pricer/rate_setup.py Rate-lattice set-up shared by both dashboards (sidebar + term structure)
lattice_pricer/display.py    Lattice -> interactive Plotly figure, tree / table DataFrames
lattice_pricer/ui.py         Streamlit helpers shared by the dashboards
tests/test_core.py           Repricing, parity and consistency tests
tests/test_credit.py         Credit engine: closed forms, Arrow-Debreu, path enumeration, calibration
tests/test_app.py, test_credit_app.py  Headless tests of the two dashboards
```

The pricing engine can be used without Streamlit:

```python
import numpy as np
from lattice_pricer import core as lp

dt, N = 0.5, 10
spot = 0.03 + 0.01 * (1 - np.exp(-dt * np.arange(1, N + 1) / 2))
r = lp.calibrate_bdt(lp.discount_factors_from_spot(spot, dt), dt, sigma=0.15, q=0.5)
bond = lp.Bond(face=100, coupon_rate=0.04, maturity=N)
print(lp.price_bond_option(r, dt, 0.5, bond, strike=100, expiry=4, kind="call", style="american").price)
```

## Assumptions and limitations

* One-factor, recombining lattice; constant or time-dependent $\sigma_i$ (BDT, including yield-volatility calibration) or constant $u,d$ (generated mode); positive rates in the calibrated and generated modes.
* Simple compounding per period; swap payments and coupons occur every period; no day-count, accrued-interest or business-day conventions.
* Floating leg is the one-period short rate, set in advance and paid in arrears.
* Futures are idealised (marking at lattice dates, no delivery options); the contract has zero value after margining.
* Credit: only the defaultable bonds and the CDS use $h$; bond options, forwards, futures, caplets, swaps and swaptions are default-free and ignore it; bond recovery is a fraction of face value paid at the end of the default period; CDS premium dates coincide with lattice periods.
* Educational tool, not investment advice.

## Deploying

Push to GitHub and deploy on [Streamlit Community Cloud](https://streamlit.io/cloud) by pointing it to `app.py` for the default-free dashboard or `credit_app.py` for the credit-risk dashboard. To publish both, create two Streamlit apps from the same repository, one for each entry point. `requirements.txt` is picked up automatically.
