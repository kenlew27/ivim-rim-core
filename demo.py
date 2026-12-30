"""A two-region example, independent of any imaging data or trained model."""
from math import sqrt


def errors(rim, core):
    """Evaluate two constant regions on a 10 by 10 square with a 6 by 6 core."""
    relative = sqrt((64 * ((rim - 30) / 30)**2 + 36 * ((core - 10) / 10)**2) / 100)
    physical = sqrt((64 * (rim - 30)**2 + 36 * (core - 10)**2) / 100)
    recovery = 100 * (rim - core) / (30 - 10)
    return relative, physical, recovery, abs(100 - recovery)


def main():
    print("Mathematical example using chosen values, independent of the study.")
    print("                  rRMSE     RMSE   Recovery   Contrast error")
    for label, rim, core in [('Reference', 30, 10), ('Estimate A', 36, 22), ('Estimate B', 20, 10)]:
        relative, physical, recovery, contrast = errors(rim, core)
        print(f"{label:<14} {relative:8.3f} {physical:8.3f} {recovery:9.1f}% {contrast:13.1f} pp")


if __name__ == "__main__":
    main()
