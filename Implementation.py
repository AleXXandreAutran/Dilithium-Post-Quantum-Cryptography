"""
Implementation.py
NON-SECURE implementation inspired by CRYSTALS-Dilithium.
"""

import hashlib
import os
from dataclasses import dataclass
from typing import Tuple, List

# 1. Parameters
@dataclass
class Params:
    n: int = 64               # polynomial size (real Dilithium: 256)
    q: int = 8380417          # same q as Dilithium
    eta: int = 2              # for the CBD distribution
    k: int = 2                # dimensions of A (k x l)
    l: int = 2
    seed_bytes: int = 32
    hash_out: int = 32        # 256 bits (truncated SHA-256)
    debug: bool = False       # enable to see more steps

P = Params()


# 2. Polynomial tools
def modq(x: int) -> int:
    return x % P.q

def poly_add(a: List[int], b: List[int]) -> List[int]:
    return [(x + y) % P.q for x, y in zip(a, b)]

def poly_sub(a: List[int], b: List[int]) -> List[int]:
    return [(x - y) % P.q for x, y in zip(a, b)]

def poly_mul(a: List[int], b: List[int]) -> List[int]:
    """
    Naive multiplication mod q and x^n + 1 (so x^n = -1).
    Complexity is O(n^2), but fine for the demo.
    """
    n = P.n
    res = [0] * n
    for i in range(n):
        ai = a[i]
        for j in range(n):
            k = i + j
            if k < n:
                res[k] = (res[k] + ai * b[j]) % P.q
            else:
                res[k - n] = (res[k - n] - ai * b[j]) % P.q
    return res

def poly_scalar_mul(a: List[int], s: int) -> List[int]:
    return [(x * s) % P.q for x in a]


# 3. Hashing and sampling
def shake128(data: bytes, outlen: int) -> bytes:
    return hashlib.shake_128(data).digest(outlen)

def hash256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()[:P.hash_out]

def cbd(byte_stream: bytes, eta: int, n: int) -> List[int]:
    """
    Simplified Centered Binomial Distribution.
    For each coefficient: (number of 1 bits over eta bits) - (number of 1 bits over eta bits).
    """
    needed_bits = 2 * eta * n
    needed_bytes = (needed_bits + 7) // 8
    if len(byte_stream) < needed_bytes:
        raise ValueError("Not enough data for CBD")
    coeffs = []
    bitpos = 0
    for _ in range(n):
        a = 0
        b = 0
        for _ in range(eta):
            byte_index = bitpos // 8
            bit_index = bitpos % 8
            bitpos += 1
            a += (byte_stream[byte_index] >> bit_index) & 1
        for _ in range(eta):
            byte_index = bitpos // 8
            bit_index = bitpos % 8
            bitpos += 1
            b += (byte_stream[byte_index] >> bit_index) & 1
        coeffs.append((a - b) % P.q)
    return coeffs

def sample_small_vector(seed: bytes, nonce: int, length: int) -> List[List[int]]:
    """
    Generates 'length' CBD polynomials.
    """
    vec = []
    for i in range(length):
        stream = shake128(seed + nonce.to_bytes(2, "little") + i.to_bytes(2, "little"), 64)
        vec.append(cbd(stream, P.eta, P.n))
    return vec

def uniform_poly(seed: bytes, i: int, j: int) -> List[int]:
    """
    Uniform polynomial mod q generated from the seed (simplified).
    """
    needed_bytes = 2 * P.n
    stream = shake128(seed + i.to_bytes(1, "little") + j.to_bytes(1, "little"), needed_bytes)
    poly = []
    for k in range(P.n):
        val = int.from_bytes(stream[2 * k:2 * k + 2], "little") % P.q
        poly.append(val)
    return poly

def matA(seed: bytes) -> List[List[List[int]]]:
    """
    Matrix A with dimensions k x l.
    """
    A = []
    for i in range(P.k):
        row = []
        for j in range(P.l):
            row.append(uniform_poly(seed, i, j))
        A.append(row)
    return A


# 4. Key structures
@dataclass
class PublicKey:
    rho: bytes
    t: List[List[int]]  # t_pub = A*s1

@dataclass
class SecretKey:
    rho: bytes
    s1: List[List[int]]
    s2: List[List[int]]
    t: List[List[int]]   # same as in pk, kept here
    tr: bytes            # hash(pk)


# 5. Simplified serialization/deserialization
def serialize_poly(poly: List[int]) -> bytes:
    out = b""
    for x in poly:
        out += x.to_bytes(4, "little")  # 32 bits are enough for q
    return out

def serialize_vec(vec: List[List[int]]) -> bytes:
    return b"".join(serialize_poly(p) for p in vec)


# 6. KeyGen
def keygen() -> Tuple[PublicKey, SecretKey]:
    seed = os.urandom(P.seed_bytes)
    rho = hash256(seed + b"rho")
    rhoprime = hash256(seed + b"rhoprime")

    A = matA(rho)

    # Secrets
    s1 = sample_small_vector(rhoprime, nonce=0, length=P.l)
    s2 = sample_small_vector(rhoprime, nonce=1, length=P.k)

    # t_pub = A * s1  (NOT + s2)
    t_pub = []
    for i in range(P.k):
        acc = [0] * P.n
        for j in range(P.l):
            acc = poly_add(acc, poly_mul(A[i][j], s1[j]))
        t_pub.append(acc)

    pk = PublicKey(rho=rho, t=t_pub)
    tr = hash256(rho + serialize_vec(t_pub))
    sk = SecretKey(rho=rho, s1=s1, s2=s2, t=t_pub, tr=tr)

    if P.debug:
        print("[DEBUG] KeyGen:")
        print("  rho =", rho.hex()[:16], "...")
        print("  tr  =", tr.hex()[:16], "...")
    return pk, sk


# 7. Signature
def sign(sk: SecretKey, message: bytes) -> Tuple[List[List[int]], bytes]:
    # mu = H(tr || m)
    mu = hash256(sk.tr + message)

    # Sample y (small) with a random seed
    y_seed = hash256(os.urandom(32) + b"y")
    y = sample_small_vector(y_seed, nonce=0, length=P.l)

    # w = A*y
    A = matA(sk.rho)
    w = []
    for i in range(P.k):
        acc = [0] * P.n
        for j in range(P.l):
            acc = poly_add(acc, poly_mul(A[i][j], y[j]))
        w.append(acc)

    # w1: simplification -> division by 2
    w1 = [[(coef // 2) % P.q for coef in poly] for poly in w]

    # Challenge c
    c = hash256(mu + serialize_vec(w1))
    c_scalar = int.from_bytes(c, "little") % P.q

    # z = y + c*s1
    z = []
    for j in range(P.l):
        cs1 = poly_scalar_mul(sk.s1[j], c_scalar)
        z.append(poly_add(y[j], cs1))

    if P.debug:
        print("[DEBUG] Sign:")
        print("  mu =", mu.hex()[:16], "...")
        print("  c  =", c.hex()[:16], "...")
    # Return (z, c). mu will be recomputed during verification.
    return z, c


# 8. Verification
def verify(pk: PublicKey, message: bytes, z: List[List[int]], c: bytes) -> bool:
    # Recompute tr & mu
    tr_check = hash256(pk.rho + serialize_vec(pk.t))
    mu_check = hash256(tr_check + message)

    c_scalar = int.from_bytes(c, "little") % P.q
    A = matA(pk.rho)

    # A*z
    Az = []
    for i in range(P.k):
        acc = [0] * P.n
        for j in range(P.l):
            acc = poly_add(acc, poly_mul(A[i][j], z[j]))
        Az.append(acc)

    # c * t_pub
    ct = []
    for i in range(P.k):
        ct.append(poly_scalar_mul(pk.t[i], c_scalar))

    # w' = A*z - c*t_pub
    wprime = []
    for i in range(P.k):
        wprime.append(poly_sub(Az[i], ct[i]))

    w1prime = [[(coef // 2) % P.q for coef in poly] for poly in wprime]

    # Recomputed challenge
    c_check = hash256(mu_check + serialize_vec(w1prime))

    if P.debug:
        print("[DEBUG] Verify:")
        print("  mu_check =", mu_check.hex()[:16], "...")
        print("  c_check  =", c_check.hex()[:16], "...")
    return c_check == c


# 9. Demo
def demo():
    # Case 1: valid signature with (pk, sk)
    print("\n[1] Key generation for the valid case")
    pk, sk = keygen()
    print(f"  - rho (pub): {pk.rho.hex()[:16]}...")
    print(f"  - t_pub: {len(pk.t)} polynomials of size {P.n}")

    print("\n[2] Message")
    msg_text = "Hello, this is a message to sign!"
    msg = msg_text.encode("utf-8")
    print(f"  - message: {msg_text}")

    print("\n[3] Signature with the valid key")
    z, c = sign(sk, msg)
    print(f"  - z: {len(z)} polynomials")
    print(f"  - c: {c.hex()[:16]}...")

    print("\n[4] Verification with the same key")
    ok = verify(pk, msg, z, c)
    print(f"  - Valid signature? {ok}")
    if ok:
        print("  ✔️  OK, the signature is accepted.")
    else:
        print("  ❌  Failure: inconsistency detected (check the modifications).")

    # Case 2: invalid signature with another secret key (from an impersonator)
    print("\n[5] Generating a second key pair for the invalid case")
    pk2, sk2 = keygen()
    print(f"  - rho (pub2): {pk2.rho.hex()[:16]}...")
    print(f"  - t_pub2: {len(pk2.t)} polynomials of size {P.n}")

    print("\n[6] Signature with the wrong secret key (sk2)")
    z_bad, c_bad = sign(sk2, msg)
    print(f"  - c_bad: {c_bad.hex()[:16]}...")

    print("\n[7] Verification with the first public key (pk)")
    ok_bad = verify(pk, msg, z_bad, c_bad)
    print(f"  - Signature accepted despite the wrong key? {ok_bad}")
    if not ok_bad:
        print("  As expected, verification fails because the secret key used is not the correct one (impersonator key).")
    else:
        print("  ❌ The invalid signature was accepted!")


if __name__ == "__main__":
    demo()
