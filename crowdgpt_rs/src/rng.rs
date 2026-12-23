//! NumPy-compatible legacy `RandomState` bits used by the coordinator's cohort
//! sampling.  Cohort members must pick the exact same windows of a shard, so the
//! Mersenne Twister seeding and Fisher-Yates loop below mirror numpy's
//! `RandomState([seed, pass]).permutation(n)`.

pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..624 {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.idx = 624;
    }

    /// Seed from an integer array, exactly like numpy's `init_by_array`.
    pub fn from_key(key: &[u32]) -> Self {
        let mut r = Self {
            mt: [0; 624],
            idx: 624,
        };
        r.init_by_array(key);
        r
    }

    pub fn from_seed(seed: u32) -> Self {
        let mut r = Self {
            mt: [0; 624],
            idx: 624,
        };
        r.init_genrand(seed);
        r
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let k = 624usize.max(key.len());
        for _ in 0..k {
            let prev = self.mt[i - 1];
            let x = (prev ^ (prev >> 30)).wrapping_mul(1_664_525);
            self.mt[i] = (self.mt[i] ^ x).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            let prev = self.mt[i - 1];
            let x = (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941);
            self.mt[i] = (self.mt[i] ^ x).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
        }
        self.mt[0] = 0x8000_0000;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[i] = v;
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// numpy's `rk_interval(max)`: mask to the next power of two and reject until <= max.
    pub fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }

    pub fn permutation(&mut self, n: usize) -> Vec<u32> {
        let mut arr: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u32) as usize;
            arr.swap(i, j);
        }
        arr
    }
}

/// Numpy `RandomState([slot, epoch]).permutation(n)`.
pub fn cohort_permutation(slot: u32, epoch: u32, n: usize) -> Vec<u32> {
    Mt19937::from_key(&[slot, epoch]).permutation(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_fixture() {
        // python3 -c "import numpy as np;
        //   print(np.random.RandomState([123,0]).permutation(10).tolist());
        //   print(np.random.RandomState([123,1]).permutation(10).tolist())"
        let a = cohort_permutation(123, 0, 10);
        let b = cohort_permutation(123, 1, 10);
        assert_eq!(a, vec![4, 8, 1, 2, 3, 7, 5, 0, 6, 9]);
        assert_eq!(b, vec![2, 0, 7, 4, 3, 1, 9, 5, 6, 8]);
    }

    #[test]
    fn matches_numpy_large_seed() {
        // python3 -c "import numpy as np; print(np.random.RandomState([1234567891, 0]).permutation(127).tolist())"
        let a = cohort_permutation(1_234_567_891, 0, 127);
        // First ten values from numpy 2.5.5.
        assert_eq!(&a[..10], &[28, 42, 67, 3, 70, 98, 124, 11, 71, 21]);
        let b = cohort_permutation(4_000_000_000, 3, 20);
        assert_eq!(
            b,
            vec![
                9, 15, 19, 10, 3, 5, 2, 17, 7, 1, 6, 11, 4, 16, 0, 14, 13, 18, 8, 12
            ]
        );
    }
}
