import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "layout"))
import disp as D
from rays import Compressor
w0 = D.w_of(800.0)
for sign in (1.0, -1.0):
    c = Compressor(300, 35.0, 46.5)
    c.gsign = sign
    w = w0 + np.linspace(-0.06, 0.06, 121)
    x0, y0, ax, ay, phi, ok = c.transfer(w)
    p = np.polyfit(w - w0, phi, 5)
    gdd, tod = 2 * p[-3], 6 * p[-4]
    ref = D.taylor(D.treacy(300, 35.0, 46.5), w0)
    print("sign", sign, "GDD", gdd, "ref", ref["GDD"], "TOD", tod, "ref", ref["TOD"])
print("x0 span", np.ptp(x0), "y0", np.ptp(y0), "ax", np.ptp(ax), "ay", np.ptp(ay), "y0 mean", y0.mean())
