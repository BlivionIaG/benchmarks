#!/usr/bin/env python3
"""Deterministic, self-contained task definitions for Paired Greedy Qwen4 Quant Comparison.

Total: 160 items across 5 categories:
  - math (40): multi-step GSM8K-style word problems with programmatically verified answers
  - code (30): Python coding tasks with hidden unit tests (HumanEval/MBPP-style)
  - stem_mcq (50): 5-option (A-E) STEM & CS reasoning multiple-choice items
  - tool_calling (30): strict JSON multi-parameter tool calls (exact name, schema, args, types)
  - long_context (10): 64K & 128K Needle-in-a-Haystack (5 depths x 2 lengths; single + multi-needle)
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any


def build_math_tasks() -> list[dict[str, Any]]:
    """40 GSM8K-style multi-step problems; every answer computed deterministically."""
    items: list[tuple[str, str, int | float]] = [
        ("m01", "A bookstore buys 45 hardcover books at $14 each and 60 paperbacks at $7 each. It sells all hardcovers at $23 each and all paperbacks at $12 each. After paying a $125 shipping fee for the whole order, what is the bookstore's net profit in dollars?",
         45 * 23 + 60 * 12 - (45 * 14 + 60 * 7) - 125),
        ("m02", "Maria cycles from Town A to Town B at 18 km/h for 2.5 hours, rests for 30 minutes, then returns along a shorter 36 km route at 24 km/h. What is the total distance she cycled in kilometers?",
         18 * 2.5 + 36),
        ("m03", "A cylindrical water tank holds 1,200 liters. At 8:00 AM it is 3/8 full. Pipe A fills it at 25 liters per minute while a drain empties it at 10 liters per minute. How many minutes does it take to fill the tank completely?",
         (1200 - 1200 * 3 // 8) // (25 - 10)),
        ("m04", "A baker has 18 kg of flour. Each batch of sourdough uses 750 g of flour and yields 4 loaves. Each batch of rye uses 600 g and yields 3 loaves. If the baker makes 12 batches of sourdough and uses all remaining flour for rye, how many total loaves are produced?",
         12 * 4 + ((18000 - 12 * 750) // 600) * 3),
        ("m05", "In a school of 480 students, 55% play a sport. Of those who play a sport, 1/3 play soccer, 1/4 play basketball, and the rest play tennis. How many students play tennis?",
         (480 * 55 // 100) - (480 * 55 // 100) // 3 - (480 * 55 // 100) // 4),
        ("m06", "Three friends split a restaurant bill of $168 equally. Before leaving, they add a 25% tip on the original bill, split equally, and one friend also pays an extra $9 for a dessert they ordered alone. How much did that friend pay in total, in dollars?",
         (168 * 125 // 100) // 3 + 9),
        ("m07", "A factory produces 140 widgets per hour on Line 1 and 95 widgets per hour on Line 2. Line 1 runs for 6 hours and Line 2 runs for 8 hours. If 4% of Line 1's output and 6% of Line 2's output fail inspection (rounded down to whole widgets), wait: compute exact count — 4% of 840 is 33.6, so instead Line 1 runs for 5 hours and Line 2 runs for 8 hours? Let's compute: 140*5=700, 4% of 700 = 28; 95*8=760, 5% of 760 = 38. How many passing widgets are produced in total?",
         (140 * 5 - 140 * 5 * 4 // 100) + (95 * 8 - 95 * 8 * 5 // 100)),
        ("m08", "A train 240 meters long travels at 90 km/h. How many seconds does it take to completely pass a bridge that is 360 meters long?",
         (240 + 360) // 25),
        ("m09", "Liam saves $85 every month for the first year, then increases his monthly saving by $35 in the second year. At the end of two years, he spends 3/8 of his savings on a laptop. How much money does he have left, in dollars?",
         1537.5),
        ("m10", "An auditorium has 24 rows. The first row has 18 seats, and each subsequent row has 2 more seats than the previous row. How many total seats are in the auditorium?",
         24 * (18 + (18 + 23 * 2)) // 2),
        ("m11", "A mixture of 60 liters is 30% acid and 70% water. How many liters of pure acid must be added to make the mixture 40% acid?",
         10),
        ("m12", "Pump A can empty a pool in 6 hours, Pump B in 12 hours, and Pump C in 4 hours. If all three pumps run together, how many hours will it take to empty the pool?",
         2),
        ("m13", "A retailer marks up a jacket by 60% over its $50 wholesale cost, then offers a 25% sale discount on the marked price. Finally, a coupon takes $6 off the sale price. What is the customer's final price in dollars?",
         50 * 160 // 100 * 75 // 100 - 6),
        ("m14", "The sum of three consecutive odd integers is 141. What is the product of the smallest and largest of the three integers?",
         45 * 49),
        ("m15", "A rectangular garden is 3 meters longer than twice its width. If its perimeter is 78 meters, what is its area in square meters?",
         12 * 27),
        ("m16", "In a jar there are 5 red, 7 blue, and 8 green marbles. How many marbles must you draw without looking to be 100% certain of having at least 3 marbles of the same color? Wait: 2*3+1=7.",
         7),
        ("m17", "A server cluster has 16 nodes, each drawing 320 W continuously. Electricity costs $0.15 per kWh. What is the total electricity cost for running the cluster for 25 days, in dollars?",
         460.8),
        ("m18", "Elena scored 84, 79, 92, and 88 on her first four exams. What score does she need on her fifth exam so that her mean score across all five exams is exactly 87?",
         87 * 5 - (84 + 79 + 92 + 88)),
        ("m19", "A car depreciates by 20% in its first year and 15% in its second year. If its original price was $30,000, what is its value after two years, in dollars?",
         30000 * 80 // 100 * 85 // 100),
        ("m20", "Two integers have a sum of 95 and a difference of 27. What is their product?",
         61 * 34),
        ("m21", "A courier delivers packages over 3 days. On Day 2 she delivers 14 more than on Day 1. On Day 3 she delivers twice as many as on Day 1. If she delivers 190 packages in total, how many did she deliver on Day 3?",
         2 * ((190 - 14) // 4)),
        ("m22", "How many integers between 1 and 500 (inclusive) are divisible by 4 or 6?",
         500 // 4 + 500 // 6 - 500 // 12),
        ("m23", "A coffee shop sells small lattes for $4 and large lattes for $6. On Tuesday it sold 110 lattes for a total of $530. How many large lattes were sold?",
         (530 - 4 * 110) // 2),
        ("m24", "A carpenter cuts a 9.6-meter plank into pieces of 40 cm each. Each cut wastes 0 cm (ideal thin blade). If he sells each piece for $7 and spends $110 on the plank and tools, what is his net profit in dollars?",
         (960 // 40) * 7 - 110),
        ("m25", "If 8 workers build 24 identical tables in 6 days, how many days will it take 12 workers to build 60 identical tables (all working at the same constant rate)?",
         10),
        ("m26", "A palindrome number lies between 300 and 400. The sum of its digits is 14. What is the number?",
         383),
        ("m27", "A printer prints 42 pages per minute in black-and-white and 18 pages per minute in color. It prints a 378-page B&W report, pauses 4 minutes to swap toner, then prints a 162-page color brochure. What is the total elapsed time in minutes?",
         378 // 42 + 4 + 162 // 18),
        ("m28", "An investor puts $4,000 into Account A earning 5% simple interest per year and $6,000 into Account B earning 8% simple interest per year. How much total interest (in dollars) is earned after 4 years?",
         (4000 * 5 + 6000 * 8) * 4 // 100),
        ("m29", "A clock gains 3 minutes every 2 hours. If it is set accurately at 6:00 AM, how many minutes ahead of the true time will it be when the true time is 10:00 PM the same day?",
         (16 // 2) * 3),
        ("m30", "A box contains 12 red balls and 8 blue balls. After adding x blue balls, the probability of randomly picking a red ball becomes 3/8. What is x?",
         (12 * 8 // 3) - 12 - 8),
        ("m31", "A hiker ascends a trail at 3 km/h and descends the same trail at 6 km/h. If the total hiking time (no stops) is 6 hours, what is the one-way length of the trail in kilometers?",
         12),
        ("m32", "A warehouse stores crates in stacks of 15. After shipping 7 full stacks and 9 individual crates from another stack, 186 crates remain. How many crates were in the warehouse originally?",
         186 + 7 * 15 + 9),
        ("m33", "A number leaves remainder 3 when divided by 5, and remainder 2 when divided by 7. What is the smallest positive integer satisfying both conditions?",
         23),
        ("m34", "A right triangle has legs of length 20 cm and 21 cm. What is the sum of its perimeter and the length of its hypotenuse, in centimeters?",
         (20 + 21 + 29) + 29),
        ("m35", "A subscription costs $12/month if paid monthly, or $108/year if paid annually. If 15 team members switch from monthly to annual billing, how much does the company save in one year, in dollars?",
         15 * (12 * 12 - 108)),
        ("m36", "A sequence starts with a1 = 4, a2 = 7, and each subsequent term is given by a_n = 2 * a_{n-1} - a_{n-2} + 2. What is a7?",
         0),  # computed below
        ("m37", "How many distinct 4-digit even numbers can be formed using the digits {1, 2, 3, 4, 5} without repetition?",
         2 * 4 * 3 * 2),
        ("m38", "A boat travels 42 km downstream in 2 hours and returns the same 42 km upstream in 3.5 hours. What is the speed of the river current in km/h?",
         4.5),
        ("m39", "A baker divides 168 cookies into small boxes of 8 and large boxes of 12. If there are twice as many small boxes as large boxes, how many total boxes are used?",
         (168 // (2 * 8 + 12)) * 3),
        ("m40", "A library fines $0.25 per day for the first 4 days a book is overdue and $0.60 per day for each additional day. If a patron returns 3 books each 9 days overdue, what is the total fine in dollars?",
         12),
    ]
    # Clean wording on m07 & m16 (remove authoring notes) and verify m36, m11, m33, m38, m40
    a = [0, 4, 7]
    for _ in range(3, 8):
        a.append(2 * a[-1] - a[-2] + 2)
    cleaned: list[dict[str, Any]] = []
    overrides = {
        "m07": (
            "A factory produces 140 widgets per hour on Line 1 and 95 widgets per hour on Line 2. "
            "Line 1 runs for 5 hours and Line 2 runs for 8 hours. If 4% of Line 1's output and 5% of "
            "Line 2's output fail inspection, how many passing widgets are produced in total?",
            (140 * 5 - 140 * 5 * 4 // 100) + (95 * 8 - 95 * 8 * 5 // 100),
        ),
        "m16": (
            "In a jar there are 5 red, 7 blue, and 8 green marbles. How many marbles must you draw "
            "without looking to be 100% certain of having at least 3 marbles of the same color?",
            7,
        ),
        "m36": (items[35][1], a[7]),
    }
    # Programmatic sanity assertions
    assert 0.30 * 60 + 10 == 0.40 * (60 + 10)
    assert abs((1 / 6 + 1 / 12 + 1 / 4) * 2 - 1.0) < 1e-12
    assert 12 / 3 + 12 / 6 == 6
    assert 23 % 5 == 3 and 23 % 7 == 2 and all(not (x % 5 == 3 and x % 7 == 2) for x in range(1, 23))
    assert (21 - 12) / 2 == 4.5 and 42 / 2 == 21 and 42 / 3.5 == 12
    assert 3 * (4 * 0.25 + 5 * 0.60) == 12.0
    assert (20 * 20 + 21 * 21) == 29 * 29
    assert (190 - 14) % 4 == 0
    assert (530 - 4 * 110) % 2 == 0
    assert 168 % (2 * 8 + 12) == 0

    for tid, q, ans in items:
        if tid in overrides:
            q, ans = overrides[tid]
        cleaned.append({
            "id": tid,
            "category": "math",
            "max_tokens": 1536,
            "prompt": (
                "Solve the following math problem step by step. "
                "End your response with a single final line of the form `Answer: <number>` "
                "(plain number, no units or commas).\n\n" + q
            ),
            "answer": ans,
        })
    assert len(cleaned) == 40
    return cleaned


def build_code_tasks() -> list[dict[str, Any]]:
    """30 executable Python tasks with hidden unit tests and verified reference solutions."""
    specs = [
        ("c01", "Write a Python function `two_sum_sorted(nums: list[int], target: int) -> list[int]` that returns the 0-based indices `[i, j]` (`i < j`) of two elements in a sorted ascending list that sum to `target`, or `[]` if none exist.",
         "def two_sum_sorted(nums, target):\n    l, r = 0, len(nums) - 1\n    while l < r:\n        s = nums[l] + nums[r]\n        if s == target: return [l, r]\n        if s < target: l += 1\n        else: r -= 1\n    return []\n",
         "assert two_sum_sorted([2,7,11,15], 9)==[0,1]\nassert two_sum_sorted([-3,0,3,5], 0)==[0,2]\nassert two_sum_sorted([1,2,3], 10)==[]\nassert two_sum_sorted([], 0)==[]\nassert two_sum_sorted([1,3,3,6], 6)==[1,2]\n"),
        ("c02", "Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or touching intervals (e.g. `[1,3]` and `[3,5]` merge to `[1,5]`) and returns them sorted by start.",
         "def merge_intervals(intervals):\n    if not intervals: return []\n    arr = sorted([list(x) for x in intervals])\n    out = [arr[0]]\n    for s, e in arr[1:]:\n        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n    return out\n",
         "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\nassert merge_intervals([[5,7],[1,2],[2,6]])==[[1,7]]\n"),
        ("c03", "Write `is_valid_brackets(s: str) -> bool` returning True iff brackets `()[]{}` are properly balanced and nested (ignore non-bracket characters).",
         "def is_valid_brackets(s):\n    mp = {')':'(',']':'[','}':'{'}\n    st = []\n    for ch in s:\n        if ch in '([{': st.append(ch)\n        elif ch in mp:\n            if not st or st.pop() != mp[ch]: return False\n    return not st\n",
         "assert is_valid_brackets('({[]})') is True\nassert is_valid_brackets('a(b[c]d)e') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets('') is True\nassert is_valid_brackets(']') is False\n"),
        ("c04", "Write `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.",
         "def longest_unique_substring(s):\n    seen = {}\n    best = l = 0\n    for r, ch in enumerate(s):\n        if ch in seen and seen[ch] >= l: l = seen[ch] + 1\n        seen[ch] = r\n        best = max(best, r - l + 1)\n    return best\n",
         "assert longest_unique_substring('abcabcbb')==3\nassert longest_unique_substring('bbbbb')==1\nassert longest_unique_substring('pwwkew')==3\nassert longest_unique_substring('')==0\nassert longest_unique_substring('dvdf')==3\n"),
        ("c05", "Write `rle_encode(s: str) -> str` for run-length encoding: replace runs of identical chars with `<char><count>` (e.g. `'aaabbc'` -> `'a3b2c1'`). Return `''` for empty string.",
         "def rle_encode(s):\n    if not s: return ''\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur: cnt += 1\n        else: out.append(f'{cur}{cnt}'); cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)\n",
         "assert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('')==''\nassert rle_encode('x')=='x1'\nassert rle_encode('aaaa')=='a4'\nassert rle_encode('abab')=='a1b1a1b1'\n"),
        ("c06", "Write `rotate_matrix_90(mat: list[list[int]]) -> list[list[int]]` that returns a NEW n×n matrix rotated 90 degrees clockwise (do not mutate input).",
         "def rotate_matrix_90(mat):\n    if not mat: return []\n    n = len(mat)\n    return [[mat[n-1-r][c] for r in range(n)] for c in range(n)]\n",
         "m=[[1,2,3],[4,5,6],[7,8,9]]\nassert rotate_matrix_90(m)==[[7,4,1],[8,5,2],[9,6,3]]\nassert m==[[1,2,3],[4,5,6],[7,8,9]]\nassert rotate_matrix_90([[1]])==[[1]]\nassert rotate_matrix_90([])==[]\n"),
        ("c07", "Write `prime_factors(n: int) -> list[int]` returning the sorted list of prime factors of `n >= 2` with multiplicity (return `[]` for `n < 2`).",
         "def prime_factors(n):\n    if n < 2: return []\n    out = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            out.append(d); n //= d\n        d += 1 if d == 2 else 2\n    if n > 1: out.append(n)\n    return out\n",
         "assert prime_factors(1)==[]\nassert prime_factors(2)==[2]\nassert prime_factors(84)==[2,2,3,7]\nassert prime_factors(97)==[97]\nassert prime_factors(360)==[2,2,2,3,3,5]\n"),
        ("c08", "Write `group_anagrams(words: list[str]) -> list[list[str]]` grouping words that are anagrams (case-sensitive). Each group sorted lexicographically, and groups sorted by their first word.",
         "def group_anagrams(words):\n    d = {}\n    for w in words:\n        k = ''.join(sorted(w))\n        d.setdefault(k, []).append(w)\n    return sorted([sorted(v) for v in d.values()], key=lambda g: g[0])\n",
         "assert group_anagrams(['eat','tea','tan','ate','nat','bat'])==[['ate','eat','tea'],['bat'],['nat','tan']]\nassert group_anagrams([])==[]\nassert group_anagrams(['a','a'])==[['a','a']]\n"),
        ("c09", "Write `coin_change_min(coins: list[int], amount: int) -> int` returning the minimum number of coins needed to make `amount` (infinite supply), or `-1` if impossible. `amount == 0` returns `0`.",
         "def coin_change_min(coins, amount):\n    INF = amount + 1\n    dp = [0] + [INF]*amount\n    for c in coins:\n        if c <= 0: continue\n        for a in range(c, amount + 1):\n            if dp[a-c] + 1 < dp[a]: dp[a] = dp[a-c] + 1\n    return dp[amount] if dp[amount] <= amount else -1\n",
         "assert coin_change_min([1,5,10,25], 30)==2\nassert coin_change_min([2], 3)==-1\nassert coin_change_min([1,3,4], 6)==2\nassert coin_change_min([5], 0)==0\n"),
        ("c10", "Write `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero, like C/int(a/b)).",
         "def eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+','-','*','/'):\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a+b)\n            elif t == '-': st.append(a-b)\n            elif t == '*': st.append(a*b)\n            else: st.append(int(a/b))\n        else: st.append(int(t))\n    return st[0]\n",
         "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['-7','3','/'])==-2\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22\n"),
        ("c11", "Write `kth_largest(nums: list[int], k: int) -> int` returning the `k`-th largest element (1-indexed, duplicates count separately).",
         "def kth_largest(nums, k):\n    return sorted(nums, reverse=True)[k-1]\n",
         "assert kth_largest([3,2,1,5,6,4], 2)==5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4)==4\nassert kth_largest([-1,-5,0], 3)==-5\n"),
        ("c12", "Write `max_subarray_sum(nums: list[int]) -> int` returning the maximum sum of any non-empty contiguous subarray (Kadane's algorithm).",
         "def max_subarray_sum(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
         "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray_sum([-5,-2,-9])==-2\nassert max_subarray_sum([7])==7\nassert max_subarray_sum([1,2,3])==6\n"),
        ("c13", "Write `product_except_self(nums: list[int]) -> list[int]` returning a list where index `i` is the product of all elements except `nums[i]`, WITHOUT using division.",
         "def product_except_self(nums):\n    n = len(nums)\n    out = [1]*n\n    p = 1\n    for i in range(n):\n        out[i] = p; p *= nums[i]\n    s = 1\n    for i in range(n-1, -1, -1):\n        out[i] *= s; s *= nums[i]\n    return out\n",
         "assert product_except_self([1,2,3,4])==[24,12,8,6]\nassert product_except_self([-1,1,0,-3,3])==[0,0,9,0,0]\nassert product_except_self([0,0,2])==[0,0,0]\nassert product_except_self([5])==[1]\n"),
        ("c14", "Write `spiral_order(mat: list[list[int]]) -> list[int]` returning elements of an m×n matrix in clockwise spiral order.",
         "def spiral_order(mat):\n    if not mat or not mat[0]: return []\n    t, b, l, r = 0, len(mat)-1, 0, len(mat[0])-1\n    out = []\n    while t <= b and l <= r:\n        for c in range(l, r+1): out.append(mat[t][c])\n        t += 1\n        for row in range(t, b+1): out.append(mat[row][r])\n        r -= 1\n        if t <= b:\n            for c in range(r, l-1, -1): out.append(mat[b][c])\n            b -= 1\n        if l <= r:\n            for row in range(b, t-1, -1): out.append(mat[row][l])\n            l += 1\n    return out\n",
         "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]])==[1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([])==[]\nassert spiral_order([[7]])==[7]\n"),
        ("c15", "Write `shortest_path_bfs(graph: dict[str, list[str]], start: str, goal: str) -> int` returning the fewest edges from `start` to `goal` in an unweighted directed graph, or `-1` if unreachable (`start == goal` returns `0`).",
         "from collections import deque\ndef shortest_path_bfs(graph, start, goal):\n    if start == goal: return 0\n    q = deque([(start, 0)])\n    vis = {start}\n    while q:\n        u, d = q.popleft()\n        for v in graph.get(u, []):\n            if v == goal: return d + 1\n            if v not in vis:\n                vis.add(v); q.append((v, d + 1))\n    return -1\n",
         "g={'a':['b','c'],'b':['d'],'c':['d','e'],'d':['f'],'e':[],'f':[]}\nassert shortest_path_bfs(g,'a','f')==3\nassert shortest_path_bfs(g,'a','a')==0\nassert shortest_path_bfs(g,'e','a')==-1\nassert shortest_path_bfs(g,'a','z')==-1\n"),
        ("c16", "Write `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the `k` most frequent integers, breaking ties by smaller integer value first.",
         "from collections import Counter\ndef top_k_frequent(nums, k):\n    c = Counter(nums)\n    return [x for x, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]\n",
         "assert top_k_frequent([1,1,1,2,2,3], 2)==[1,2]\nassert top_k_frequent([4,2,2,4,1,3], 2)==[2,4]\nassert top_k_frequent([5], 1)==[5]\n"),
        ("c17", "Write `edit_distance(a: str, b: str) -> int` computing Levenshtein distance (insert, delete, substitute cost 1).",
         "def edit_distance(a, b):\n    m, n = len(a), len(b)\n    dp = list(range(n+1))\n    for i in range(1, m+1):\n        prev, dp[0] = dp[0], i\n        for j in range(1, n+1):\n            cur = dp[j]\n            dp[j] = prev if a[i-1]==b[j-1] else 1 + min(prev, dp[j], dp[j-1])\n            prev = cur\n    return dp[n]\n",
         "assert edit_distance('kitten','sitting')==3\nassert edit_distance('','abc')==3\nassert edit_distance('abc','abc')==0\nassert edit_distance('intention','execution')==5\n"),
        ("c18", "Write `binary_search_first(nums: list[int], target: int) -> int` returning the FIRST index where `target` appears in sorted list `nums`, or `-1` if absent.",
         "def binary_search_first(nums, target):\n    l, r, ans = 0, len(nums)-1, -1\n    while l <= r:\n        m = (l + r) // 2\n        if nums[m] >= target:\n            if nums[m] == target: ans = m\n            r = m - 1\n        else: l = m + 1\n    return ans\n",
         "assert binary_search_first([1,2,2,2,3,4], 2)==1\nassert binary_search_first([1,2,3], 5)==-1\nassert binary_search_first([], 1)==-1\nassert binary_search_first([2,2,2], 2)==0\n"),
        ("c19", "Write `flatten(nested) -> list` that recursively flattens arbitrarily nested Python `list` or `tuple` objects (preserving strings and other values intact).",
         "def flatten(nested):\n    out = []\n    for x in nested:\n        if isinstance(x, (list, tuple)): out.extend(flatten(x))\n        else: out.append(x)\n    return out\n",
         "assert flatten([1,[2,(3,4)],[[5]],'ab'])==[1,2,3,4,5,'ab']\nassert flatten([])==[]\nassert flatten([(),[[]]])==[]\n"),
        ("c20", "Write `roman_to_int(s: str) -> int` converting a valid uppercase Roman numeral string to its integer value.",
         "def roman_to_int(s):\n    v = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    tot = 0\n    for i, ch in enumerate(s):\n        if i+1 < len(s) and v[ch] < v[s[i+1]]: tot -= v[ch]\n        else: tot += v[ch]\n    return tot\n",
         "assert roman_to_int('III')==3\nassert roman_to_int('LVIII')==58\nassert roman_to_int('MCMXCIV')==1994\nassert roman_to_int('CDXLIV')==444\n"),
        ("c21", "Write `longest_increasing_subseq(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence.",
         "from bisect import bisect_left\ndef longest_increasing_subseq(nums):\n    tails = []\n    for x in nums:\n        i = bisect_left(tails, x)\n        if i == len(tails): tails.append(x)\n        else: tails[i] = x\n    return len(tails)\n",
         "assert longest_increasing_subseq([10,9,2,5,3,7,101,18])==4\nassert longest_increasing_subseq([7,7,7,7])==1\nassert longest_increasing_subseq([])==0\nassert longest_increasing_subseq([0,1,0,3,2,3])==4\n"),
        ("c22", "Write `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` for nodes `0..n-1` where `(u, v)` means `u` before `v`. Always pick the smallest available node index (lexicographically smallest topological order). Return `[]` if there is a cycle.",
         "import heapq\ndef topo_sort(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0]*n\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    h = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h)\n        out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    return out if len(out) == n else []\n",
         "assert topo_sort(4, [(1,0),(2,0),(3,1),(3,2)])==[3,1,2,0]\nassert topo_sort(2, [(0,1),(1,0)])==[]\nassert topo_sort(3, [])==[0,1,2]\nassert topo_sort(4, [(0,2),(1,2),(2,3)])==[0,1,2,3]\n"),
        ("c23", "Write `lru_eval(capacity: int, ops: list[tuple]) -> list[int]` processing LRU cache operations `('put', key, val)` and `('get', key)` (return value or `-1` on miss). Return list of results for all `'get'` ops.",
         "from collections import OrderedDict\ndef lru_eval(capacity, ops):\n    od = OrderedDict()\n    out = []\n    for op in ops:\n        if op[0] == 'get':\n            k = op[1]\n            if k in od: od.move_to_end(k); out.append(od[k])\n            else: out.append(-1)\n        else:\n            k, v = op[1], op[2]\n            if k in od: od.move_to_end(k)\n            od[k] = v\n            if len(od) > capacity: od.popitem(last=False)\n    return out\n",
         "assert lru_eval(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)])==[1,-1,-1,3,4]\nassert lru_eval(1, [('put',1,10),('put',1,20),('get',1)])==[20]\n"),
        ("c24", "Write `parse_csv_line(line: str) -> list[str]` parsing a single CSV line supporting double-quoted fields containing commas and escaped quotes `\"\"`.",
         "def parse_csv_line(line):\n    fields, cur, i, n, in_q = [], [], 0, len(line), False\n    while i < n:\n        ch = line[i]\n        if in_q:\n            if ch == '\"':\n                if i+1 < n and line[i+1] == '\"': cur.append('\"'); i += 1\n                else: in_q = False\n            else: cur.append(ch)\n        else:\n            if ch == '\"': in_q = True\n            elif ch == ',': fields.append(''.join(cur)); cur = []\n            else: cur.append(ch)\n        i += 1\n    fields.append(''.join(cur))\n    return fields\n",
         "assert parse_csv_line('a,\"b,c\",\"d\"\"e\",f')==['a','b,c','d\"e','f']\nassert parse_csv_line('a,,b')==['a','','b']\nassert parse_csv_line('')==['']\nassert parse_csv_line('\"only,one\"')==['only,one']\n"),
        ("c25", "Write `count_islands(grid: list[list[int]]) -> int` counting 4-directionally connected components of `1`s in a 2D grid of `0`s and `1`s without mutating `grid`.",
         "def count_islands(grid):\n    if not grid or not grid[0]: return 0\n    m, n = len(grid), len(grid[0])\n    vis = set()\n    cnt = 0\n    for r in range(m):\n        for c in range(n):\n            if grid[r][c] == 1 and (r,c) not in vis:\n                cnt += 1\n                st = [(r,c)]; vis.add((r,c))\n                while st:\n                    x, y = st.pop()\n                    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):\n                        nx, ny = x+dx, y+dy\n                        if 0<=nx<m and 0<=ny<n and grid[nx][ny]==1 and (nx,ny) not in vis:\n                            vis.add((nx,ny)); st.append((nx,ny))\n    return cnt\n",
         "g=[[1,1,0,0],[1,0,0,1],[0,0,1,1],[0,0,0,0]]\nassert count_islands(g)==2\nassert g[0][0]==1\nassert count_islands([])==0\nassert count_islands([[0,0],[0,0]])==0\nassert count_islands([[1,0],[0,1]])==2\n"),
        ("c26", "Write `version_compare(v1: str, v2: str) -> int` comparing dot-separated numeric version strings (ignoring leading zeros and trailing `.0` segments). Return `-1` if `v1 < v2`, `1` if `v1 > v2`, `0` if equal.",
         "def version_compare(v1, v2):\n    a = [int(x) for x in v1.split('.')]\n    b = [int(x) for x in v2.split('.')]\n    m = max(len(a), len(b))\n    a += [0]*(m-len(a)); b += [0]*(m-len(b))\n    return -1 if a < b else (1 if a > b else 0)\n",
         "assert version_compare('1.01','1.001')==0\nassert version_compare('1.0','1.0.0')==0\nassert version_compare('0.1','1.1')==-1\nassert version_compare('2.10','2.9')==1\n"),
        ("c27", "Write `subarray_sum_count(nums: list[int], k: int) -> int` counting contiguous subarrays whose elements sum to `k` (elements may be negative or zero).",
         "def subarray_sum_count(nums, k):\n    pref = {0: 1}\n    s = cnt = 0\n    for x in nums:\n        s += x\n        cnt += pref.get(s - k, 0)\n        pref[s] = pref.get(s, 0) + 1\n    return cnt\n",
         "assert subarray_sum_count([1,1,1], 2)==2\nassert subarray_sum_count([1,2,3], 3)==2\nassert subarray_sum_count([1,-1,0], 0)==3\nassert subarray_sum_count([3,4,-7,1,3,3,1,-4], 7)==4\n"),
        ("c28", "Write `min_window_substring(s: str, t: str) -> str` returning the shortest contiguous substring of `s` containing every character of `t` (with multiplicity), or `''` if none exists (assume unique minimum if present).",
         "from collections import Counter\ndef min_window_substring(s, t):\n    if not t or not s: return ''\n    need = Counter(t)\n    have = {}\n    formed, req = 0, len(need)\n    l = 0; best = (len(s)+1, 0, 0)\n    for r, ch in enumerate(s):\n        have[ch] = have.get(ch, 0) + 1\n        if ch in need and have[ch] == need[ch]: formed += 1\n        while formed == req:\n            if r - l + 1 < best[0]: best = (r - l + 1, l, r)\n            lc = s[l]; have[lc] -= 1\n            if lc in need and have[lc] < need[lc]: formed -= 1\n            l += 1\n    return '' if best[0] > len(s) else s[best[1]:best[2]+1]\n",
         "assert min_window_substring('ADOBECODEBANC','ABC')=='BANC'\nassert min_window_substring('a','a')=='a'\nassert min_window_substring('a','aa')==''\nassert min_window_substring('aaflslflsldkalskaaa','aaa')=='aaa'\n"),
        ("c29", "Write `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into a space-separated sequence of one or more words from `word_dict` (words reusable).",
         "def word_break(s, word_dict):\n    ws = set(word_dict)\n    n = len(s)\n    dp = [True] + [False]*n\n    for i in range(1, n+1):\n        for j in range(i):\n            if dp[j] and s[j:i] in ws:\n                dp[i] = True; break\n    return dp[n]\n",
         "assert word_break('leetcode',['leet','code']) is True\nassert word_break('applepenapple',['apple','pen']) is True\nassert word_break('catsandog',['cats','dog','sand','and','cat']) is False\nassert word_break('',['a']) is True\n"),
        ("c30", "Write `trapping_rain_water(heights: list[int]) -> int` computing how much water can be trapped after raining given non-negative bar heights of width 1.",
         "def trapping_rain_water(heights):\n    l, r = 0, len(heights)-1\n    lm = rm = water = 0\n    while l < r:\n        if heights[l] < heights[r]:\n            lm = max(lm, heights[l]); water += lm - heights[l]; l += 1\n        else:\n            rm = max(rm, heights[r]); water += rm - heights[r]; r -= 1\n    return water\n",
         "assert trapping_rain_water([0,1,0,2,1,0,1,3,2,1,2,1])==6\nassert trapping_rain_water([4,2,0,3,2,5])==9\nassert trapping_rain_water([])==0\nassert trapping_rain_water([1,2,3])==0\n"),
    ]
    out = []
    for cid, prompt, ref, tests in specs:
        out.append({
            "id": cid,
            "category": "code",
            "max_tokens": 2048,
            "prompt": (
                "Solve the following Python programming task. "
                "Return ONLY valid Python code inside a single ```python ... ``` block "
                "(no extra prose outside the fence if possible).\n\n" + prompt
            ),
            "ref_solution": ref,
            "tests": tests,
        })
    assert len(out) == 30
    return out


def build_stem_mcq_tasks() -> list[dict[str, Any]]:
    """50 5-option (A-E) STEM & CS reasoning questions with exact letter match."""
    raw = [
        # Physics (10)
        ("s01", "A ball is thrown vertically upward with initial speed 20 m/s (use g = 10 m/s²). What is its maximum height above the launch point?",
         ["10 m", "15 m", "20 m", "40 m", "5 m"], "C"),
        ("s02", "Two resistors of 6 Ω and 12 Ω are connected in parallel, and this combination is connected in series with a 5 Ω resistor across a 27 V battery. What is the total current from the battery?",
         ["1.5 A", "2.0 A", "3.0 A", "4.5 A", "9.0 A"], "C"),
        ("s03", "An ideal monatomic gas undergoes an isothermal expansion at constant temperature T, doubling its volume. How does its internal energy U change?",
         ["Doubles", "Halves", "Increases by RT ln 2", "Remains unchanged", "Decreases by RT ln 2"], "D"),
        ("s04", "A Carnot engine operates between reservoirs at 600 K and 300 K. If it absorbs 800 J of heat from the hot reservoir per cycle, how much work does it produce?",
         ["200 J", "300 J", "400 J", "500 J", "600 J"], "C"),
        ("s05", "If the distance between two point charges is tripled while both charges are doubled, by what factor does the electrostatic force between them change?",
         ["2/3", "4/9", "4/3", "2/9", "9/4"], "B"),
        ("s06", "A wave has frequency 250 Hz and wavelength 1.36 m. What is its speed?",
         ["184 m/s", "251 m/s", "340 m/s", "680 m/s", "170 m/s"], "C"),
        ("s07", "A 2 kg block slides with speed 6 m/s on a frictionless surface and collides completely inelastically with a stationary 4 kg block. What is their common speed after the collision?",
         ["1 m/s", "2 m/s", "3 m/s", "4 m/s", "6 m/s"], "B"),
        ("s08", "Which Maxwell equation directly expresses the absence of magnetic monopoles?",
         ["∇ · E = ρ/ε₀", "∇ · B = 0", "∇ × E = −∂B/∂t", "∇ × B = μ₀J + μ₀ε₀∂E/∂t", "F = q(E + v × B)"], "B"),
        ("s09", "A photon has energy 6.2 eV. Approximately what is its wavelength (hc ≈ 1240 eV·nm)?",
         ["100 nm", "200 nm", "310 nm", "400 nm", "620 nm"], "B"),
        ("s10", "An object orbits Earth in a circular orbit of radius R with speed v. To stay in a circular orbit of radius 4R, its orbital speed must be:",
         ["v / 4", "v / 2", "v / √2", "2v", "4v"], "B"),
        # Chemistry & Biology (10)
        ("s11", "What is the pH of a 0.001 M aqueous solution of HCl (assume complete dissociation at 25°C)?",
         ["1", "2", "3", "11", "13"], "C"),
        ("s12", "How many moles of O₂ are required to completely combust 2 moles of propane (C₃H₈) to CO₂ and H₂O?",
         ["5 mol", "6 mol", "8 mol", "10 mol", "12 mol"], "D"),
        ("s13", "In an oxidation-reduction reaction, the oxidizing agent is the species that:",
         ["Loses electrons and is oxidized", "Gains electrons and is reduced", "Loses protons", "Increases its oxidation state", "Lowers the activation energy"], "B"),
        ("s14", "Which molecular geometry corresponds to SF₆ according to VSEPR theory?",
         ["Tetrahedral", "Trigonal bipyramidal", "Square planar", "Octahedral", "See-saw"], "D"),
        ("s15", "According to Le Chatelier's principle, increasing pressure on the equilibrium N₂(g) + 3H₂(g) ⇌ 2NH₃(g) shifts the equilibrium:",
         ["Left toward reactants", "Right toward NH₃", "Does not shift", "Stops the reaction", "Doubles K_p"], "B"),
        ("s16", "During eukaryotic aerobic respiration, which stage produces the largest number of ATP molecules per glucose molecule?",
         ["Glycolysis", "Pyruvate oxidation", "Citric acid cycle", "Oxidative phosphorylation", "Fermentation"], "D"),
        ("s17", "In double-stranded DNA, if 22% of the bases are cytosine (C), what percentage are adenine (A)?",
         ["22%", "28%", "44%", "56%", "14%"], "B"),
        ("s18", "An enzyme speeds up a biochemical reaction primarily by:",
         ["Increasing ΔG of products", "Decreasing the activation energy", "Shifting the equilibrium constant", "Consuming itself stoichiometrically", "Raising the solution temperature"], "B"),
        ("s19", "Which organelle is primarily responsible for synthesizing and modifying proteins destined for secretion?",
         ["Smooth ER", "Rough ER", "Lysosome", "Peroxisome", "Centriole"], "B"),
        ("s20", "Two heterozygous parents (Aa × Aa) have one child. Under complete dominance, what is the probability the child exhibits the recessive phenotype?",
         ["0%", "25%", "50%", "75%", "100%"], "B"),
        # Computer Science & Architecture (15)
        ("s21", "What is the worst-case time complexity of building a binary heap from an unsorted array of n elements using Floyd's bottom-up heapify?",
         ["O(log n)", "O(n)", "O(n log n)", "O(n²)", "O(n √n)"], "B"),
        ("s22", "What is the recurrence solution for T(n) = 2T(n/2) + n log n?",
         ["Θ(n)", "Θ(n log n)", "Θ(n log² n)", "Θ(n²)", "Θ(n^{1.5})"], "C"),
        ("s23", "A direct-mapped cache has 64 lines, each holding a 64-byte block, with 32-bit byte addresses. How many bits are used for the cache tag?",
         ["18", "20", "22", "24", "26"], "B"),
        ("s24", "In TCP congestion control, during Slow Start, the congestion window (cwnd) grows approximately:",
         ["Linearly (+1 MSS per RTT)", "Exponentially (doubles per RTT)", "Logarithmically", "By +1 MSS per 2 RTTs", "Remains constant"], "B"),
        ("s25", "Which property does a spanning tree of a connected undirected graph with V vertices ALWAYS satisfy?",
         ["Has V edges", "Has V − 1 edges and no cycles", "Is unique", "Has minimum degree ≥ 2", "Is bipartite only if V is even"], "B"),
        ("s26", "In IEEE 754 binary16 (FP16), how many sign, exponent, and explicit mantissa (fraction) bits are there?",
         ["1, 8, 7", "1, 5, 10", "1, 4, 11", "1, 6, 9", "1, 7, 8"], "B"),
        ("s27", "A GPU kernel is memory-bandwidth bound with arithmetic intensity 4 FLOP/byte on a chip with 10 TFLOP/s peak compute and 500 GB/s memory bandwidth. What is its roofline peak throughput?",
         ["1 TFLOP/s", "2 TFLOP/s", "4 TFLOP/s", "5 TFLOP/s", "10 TFLOP/s"], "B"),
        ("s28", "In relational databases, which ACID property ensures that a committed transaction's effects survive subsequent power failures?",
         ["Atomicity", "Consistency", "Isolation", "Durability", "Serializability"], "D"),
        ("s29", "Which problem is proven NP-complete?",
         ["Single-source shortest paths (positive weights)", "Minimum spanning tree", "3-SAT", "Maximum bipartite matching", "2-SAT"], "C"),
        ("s30", "A 5-stage classic RISC pipeline (without forwarding) executes `ADD R1, R2, R3` immediately followed by `SUB R4, R1, R5`. What type of hazard occurs?",
         ["Structural", "Read-After-Write (RAW)", "Write-After-Read (WAR)", "Write-After-Write (WAW)", "Control"], "B"),
        ("s31", "In virtual memory with 4 KiB pages and 4-byte PTEs, what is the maximum size of a single-level page table for a 32-bit virtual address space?",
         ["1 MiB", "2 MiB", "4 MiB", "8 MiB", "16 MiB"], "C"),
        ("s32", "What is the number of edges in a complete bipartite graph K_{4,7}?",
         ["11", "14", "24", "28", "56"], "D"),
        ("s33", "Using two's complement in 8 bits, what is the decimal value of `11101100`?",
         ["-12", "-20", "-24", "-28", "236"], "B"),
        ("s34", "Which data structure achieves amortized O(1) per operation (actually O(α(n))) for disjoint-set union and find with path compression and union by rank?",
         ["Red-Black tree", "Union-Find (DSU)", "Skip list", "Trie", "Binary heap"], "B"),
        ("s35", "In Transformer multi-head attention, if hidden size d_model = 2048 and num_heads = 16, what is head_dim?",
         ["64", "96", "128", "192", "256"], "C"),
        # Math, Probability & Logic (15)
        ("s36", "What is the determinant of the 2×2 matrix [[5, 3], [7, 4]]?",
         ["-2", "-1", "1", "2", "41"], "B"),
        ("s37", "What is the derivative of f(x) = x³ · ln(x) for x > 0?",
         ["3x² ln(x)", "3x² ln(x) + x²", "3x² / x", "x³ + 3x² ln(x)", "x² (ln(x) + 1)"], "B"),
        ("s38", "Two fair 6-sided dice are rolled. What is the probability that their sum equals 8?",
         ["1/9", "5/36", "1/6", "7/36", "1/12"], "B"),
        ("s39", "A test for a disease affecting 1% of a population has 99% sensitivity and 1% false-positive rate. If a random person tests positive, what is the probability they actually have the disease?",
         ["1%", "50%", "90%", "98%", "99%"], "B"),
        ("s40", "What is the trace of A = [[2, -1, 3], [4, 5, 0], [-2, 1, -4]]?",
         ["-3", "0", "3", "7", "11"], "C"),
        ("s41", "What is the value of the definite integral ∫₀^π sin(x) dx?",
         ["0", "1", "π/2", "2", "π"], "D"),
        ("s42", "If P → Q is true and Q is false, which must be true by modus tollens?",
         ["P is true", "P is false", "P and Q are equivalent", "Nothing follows", "¬P → ¬Q is false"], "B"),
        ("s43", "What is the expectation E[X] of a geometric random variable counting trials until the first success (inclusive) with success probability p = 0.25?",
         ["2", "3", "4", "5", "8"], "C"),
        ("s44", "How many ways are there to choose 3 distinct items from 8 when order does NOT matter?",
         ["24", "42", "56", "120", "336"], "C"),
        ("s45", "What is the eigenvalue sum of any real n×n matrix A?",
         ["det(A)", "trace(A)", "rank(A)", "||A||_F", "n"], "B"),
        ("s46", "In modular arithmetic, what is 3^100 mod 7? (Hint: use Fermat's Little Theorem.)",
         ["1", "2", "3", "4", "5"], "D"),
        ("s47", "For independent random variables X, Y with Var(X) = 4 and Var(Y) = 9, what is Var(2X − Y)?",
         ["-1", "7", "17", "25", "36"], "D"),
        ("s48", "What is the limit lim_{x→0} (1 − cos x) / x²?",
         ["0", "1/4", "1/2", "1", "Does not exist"], "C"),
        ("s49", "A binary tree of height h (single node has height 0) has at most how many total nodes?",
         ["2^h", "2^h − 1", "2^{h+1} − 1", "2^{h+1}", "h² + 1"], "C"),
        ("s50", "What is the KL divergence D_KL(P || Q) when P = (1, 0) and Q = (0.5, 0.5) (in nats)?",
         ["0", "ln 2", "0.5 ln 2", "2 ln 2", "1"], "B"),
    ]
    # Programmatic checks on numerical MCQ items
    assert 32 - 6 - 6 == 20  # s23: 64 lines -> 6 index, 64B -> 6 offset, tag = 20
    assert pow(3, 100, 7) == 4  # s46
    assert 2**2 * 4 + 9 == 25  # s47
    assert math.comb(8, 3) == 56  # s44
    assert 5 * 4 - 3 * 7 == -1  # s36
    assert 2 + 5 - 4 == 3  # s40
    assert 5 + 1 / (1 / 6 + 1 / 12) == 9 and 27 / 9 == 3  # s02
    assert (20 * 20) / (2 * 10) == 20  # s01
    assert 250 * 1.36 == 340  # s06
    assert (2 * 6) / (2 + 4) == 2  # s07
    assert 1240 / 6.2 == 200  # s09
    assert (100 - 2 * 22) // 2 == 28  # s17
    assert (4 * 1024**3 // 4096) * 4 == 4 * 1024**2  # s31: 4 MiB
    assert int("11101100", 2) - 256 == -20  # s33
    assert 2048 // 16 == 128  # s35

    out = []
    letters = "ABCDE"
    for sid, q, opts, ans in raw:
        assert len(opts) == 5 and ans in letters
        opt_block = "\n".join(f"{l}) {o}" for l, o in zip(letters, opts))
        out.append({
            "id": sid,
            "category": "stem_mcq",
            "max_tokens": 1024,
            "prompt": (
                "Answer the following multiple-choice question. Reason briefly if helpful, "
                "and end your response with a single final line `Answer: <LETTER>` (one of A, B, C, D, E).\n\n"
                f"{q}\n\n{opt_block}"
            ),
            "answer": ans,
        })
    assert len(out) == 50
    return out


def build_tool_calling_tasks() -> list[dict[str, Any]]:
    """30 strict JSON multi-parameter tool-calling scenarios."""
    schemas = {
        "search_flights": {"origin": "str (3-letter IATA)", "destination": "str (3-letter IATA)", "date": "str (YYYY-MM-DD)", "passengers": "int", "cabin": "str ('economy'|'business'|'first')"},
        "book_hotel": {"city": "str", "check_in": "str (YYYY-MM-DD)", "nights": "int", "guests": "int", "breakfast_included": "bool"},
        "create_calendar_event": {"title": "str", "date": "str (YYYY-MM-DD)", "start_time": "str (HH:MM 24h)", "duration_minutes": "int", "attendees": "list[str]"},
        "query_metrics": {"service": "str", "metric": "str", "window_minutes": "int", "aggregation": "str ('avg'|'p95'|'p99'|'max')"},
        "transfer_funds": {"from_account": "str", "to_account": "str", "amount": "float", "currency": "str ('USD'|'EUR'|'GBP')"},
        "create_github_issue": {"repo": "str", "title": "str", "labels": "list[str]", "priority": "str ('low'|'medium'|'high')"},
        "convert_units": {"value": "float", "from_unit": "str", "to_unit": "str"},
        "send_email": {"to": "list[str]", "subject": "str", "urgent": "bool"},
        "restart_service": {"cluster": "str", "service": "str", "rolling": "bool", "max_unavailable": "int"},
        "set_thermostat": {"room": "str", "target_celsius": "float", "mode": "str ('heat'|'cool'|'auto')"},
    }
    cases = [
        ("t01", ["search_flights", "book_hotel", "send_email"], "Book a business-class flight from Paris CDG to Tokyo HND for 2 passengers on 2027-03-15.",
         {"name": "search_flights", "arguments": {"origin": "CDG", "destination": "HND", "date": "2027-03-15", "passengers": 2, "cabin": "business"}}),
        ("t02", ["search_flights", "book_hotel", "create_calendar_event"], "Reserve a hotel in Berlin starting 2027-05-10 for 4 nights for 3 guests, with breakfast included.",
         {"name": "book_hotel", "arguments": {"city": "Berlin", "check_in": "2027-05-10", "nights": 4, "guests": 3, "breakfast_included": True}}),
        ("t03", ["create_calendar_event", "send_email", "book_hotel"], "Schedule a 90-minute meeting titled 'Q1 Review' on 2027-01-20 at 14:30 with alice@corp.com and bob@corp.com.",
         {"name": "create_calendar_event", "arguments": {"title": "Q1 Review", "date": "2027-01-20", "start_time": "14:30", "duration_minutes": 90, "attendees": ["alice@corp.com", "bob@corp.com"]}}),
        ("t04", ["query_metrics", "restart_service", "create_github_issue"], "Check the p99 latency_ms metric for the checkout service over the last 30 minutes.",
         {"name": "query_metrics", "arguments": {"service": "checkout", "metric": "latency_ms", "window_minutes": 30, "aggregation": "p99"}}),
        ("t05", ["transfer_funds", "send_email", "query_metrics"], "Transfer 250.50 EUR from checking-01 to savings-02.",
         {"name": "transfer_funds", "arguments": {"from_account": "checking-01", "to_account": "savings-02", "amount": 250.5, "currency": "EUR"}}),
        ("t06", ["create_github_issue", "restart_service", "send_email"], "Open a high-priority issue in org/hix2 titled 'Fix KV spill race' with labels bug and kv-cache.",
         {"name": "create_github_issue", "arguments": {"repo": "org/hix2", "title": "Fix KV spill race", "labels": ["bug", "kv-cache"], "priority": "high"}}),
        ("t07", ["convert_units", "query_metrics", "set_thermostat"], "Convert 72.5 km to mi.",
         {"name": "convert_units", "arguments": {"value": 72.5, "from_unit": "km", "to_unit": "mi"}}),
        ("t08", ["send_email", "create_calendar_event", "transfer_funds"], "Send an urgent email to ops@acme.io and cto@acme.io with subject 'Outage Notice'.",
         {"name": "send_email", "arguments": {"to": ["ops@acme.io", "cto@acme.io"], "subject": "Outage Notice", "urgent": True}}),
        ("t09", ["restart_service", "query_metrics", "create_github_issue"], "Perform a rolling restart of auth-api in cluster prod-eu with max_unavailable set to 1.",
         {"name": "restart_service", "arguments": {"cluster": "prod-eu", "service": "auth-api", "rolling": True, "max_unavailable": 1}}),
        ("t10", ["set_thermostat", "convert_units", "restart_service"], "Set the living room thermostat to 21.5 degrees Celsius in heat mode.",
         {"name": "set_thermostat", "arguments": {"room": "living room", "target_celsius": 21.5, "mode": "heat"}}),
        ("t11", ["search_flights", "book_hotel", "create_calendar_event"], "Find an economy flight from London LHR to New York JFK on 2027-06-01 for 1 passenger.",
         {"name": "search_flights", "arguments": {"origin": "LHR", "destination": "JFK", "date": "2027-06-01", "passengers": 1, "cabin": "economy"}}),
        ("t12", ["book_hotel", "search_flights", "set_thermostat"], "Book a hotel in Tokyo for 2 guests checking in 2027-10-03 for 6 nights, no breakfast.",
         {"name": "book_hotel", "arguments": {"city": "Tokyo", "check_in": "2027-10-03", "nights": 6, "guests": 2, "breakfast_included": False}}),
        ("t13", ["create_calendar_event", "query_metrics", "send_email"], "Add a 45-minute event 'Standup' on 2027-02-02 starting at 09:15 for only dev@acme.io.",
         {"name": "create_calendar_event", "arguments": {"title": "Standup", "date": "2027-02-02", "start_time": "09:15", "duration_minutes": 45, "attendees": ["dev@acme.io"]}}),
        ("t14", ["query_metrics", "restart_service", "convert_units"], "Fetch the average error_rate for payments over the past 120 minutes.",
         {"name": "query_metrics", "arguments": {"service": "payments", "metric": "error_rate", "window_minutes": 120, "aggregation": "avg"}}),
        ("t15", ["transfer_funds", "book_hotel", "send_email"], "Move 1200.00 USD from main-usd to vendor-99.",
         {"name": "transfer_funds", "arguments": {"from_account": "main-usd", "to_account": "vendor-99", "amount": 1200.0, "currency": "USD"}}),
        ("t16", ["create_github_issue", "search_flights", "query_metrics"], "File a low-priority issue in team/docs titled 'Update README' with label docs.",
         {"name": "create_github_issue", "arguments": {"repo": "team/docs", "title": "Update README", "labels": ["docs"], "priority": "low"}}),
        ("t17", ["restart_service", "query_metrics", "send_email"], "Do a non-rolling restart of search-idx in staging-us with max_unavailable 0.",
         {"name": "restart_service", "arguments": {"cluster": "staging-us", "service": "search-idx", "rolling": False, "max_unavailable": 0}}),
        ("t18", ["set_thermostat", "book_hotel", "convert_units"], "Switch the office thermostat to cool mode at 19.0 Celsius.",
         {"name": "set_thermostat", "arguments": {"room": "office", "target_celsius": 19.0, "mode": "cool"}}),
        ("t19", ["send_email", "create_github_issue", "transfer_funds"], "Email hr@acme.io (not urgent) with subject 'Vacation Request'.",
         {"name": "send_email", "arguments": {"to": ["hr@acme.io"], "subject": "Vacation Request", "urgent": False}}),
        ("t20", ["convert_units", "set_thermostat", "search_flights"], "Convert 3.25 kg to lb.",
         {"name": "convert_units", "arguments": {"value": 3.25, "from_unit": "kg", "to_unit": "lb"}}),
        # Multi-turn / referent resolution (10)
        ("t21", ["search_flights", "book_hotel", "send_email"], "Earlier we booked flight from SFO to AMS on 2027-07-12 for 3 passengers (ref FL-88). Actually re-run the search with the same origin, destination, and date, but for 4 passengers in first class.",
         {"name": "search_flights", "arguments": {"origin": "SFO", "destination": "AMS", "date": "2027-07-12", "passengers": 4, "cabin": "first"}}),
        ("t22", ["book_hotel", "search_flights", "create_calendar_event"], "My conference is in Zurich starting 2027-08-20 and lasts 3 days. Book a hotel there starting the same day for those 3 nights for 1 guest with breakfast included.",
         {"name": "book_hotel", "arguments": {"city": "Zurich", "check_in": "2027-08-20", "nights": 3, "guests": 1, "breakfast_included": True}}),
        ("t23", ["query_metrics", "restart_service", "send_email"], "Alert note: cluster is prod-ap, service is billing-v2, and we had high cpu. First query the max cpu_pct for billing-v2 over the last 15 minutes.",
         {"name": "query_metrics", "arguments": {"service": "billing-v2", "metric": "cpu_pct", "window_minutes": 15, "aggregation": "max"}}),
        ("t24", ["restart_service", "query_metrics", "create_github_issue"], "The billing-v2 alerts in prod-ap did not recover. Now restart it rolling with max_unavailable 2.",
         {"name": "restart_service", "arguments": {"cluster": "prod-ap", "service": "billing-v2", "rolling": True, "max_unavailable": 2}}),
        ("t25", ["create_github_issue", "restart_service", "query_metrics"], "After investigating team/runtime, log a medium-priority issue titled 'OOM on batch 64' tagged memory and perf.",
         {"name": "create_github_issue", "arguments": {"repo": "team/runtime", "title": "OOM on batch 64", "labels": ["memory", "perf"], "priority": "medium"}}),
        ("t26", ["transfer_funds", "send_email", "book_hotel"], "Invoice INV-44 is for 99.75 GBP payable to acct-uk-7. Pay it from treasury-gbp.",
         {"name": "transfer_funds", "arguments": {"from_account": "treasury-gbp", "to_account": "acct-uk-7", "amount": 99.75, "currency": "GBP"}}),
        ("t27", ["create_calendar_event", "send_email", "search_flights"], "Shift the 60-minute 'Design Sync' from 2027-04-10 to 2027-04-12 at 16:00, keeping attendees eve@acme.io and dan@acme.io.",
         {"name": "create_calendar_event", "arguments": {"title": "Design Sync", "date": "2027-04-12", "start_time": "16:00", "duration_minutes": 60, "attendees": ["eve@acme.io", "dan@acme.io"]}}),
        ("t28", ["set_thermostat", "query_metrics", "convert_units"], "The bedroom is too warm; switch its thermostat to auto mode targeting 20.0 C.",
         {"name": "set_thermostat", "arguments": {"room": "bedroom", "target_celsius": 20.0, "mode": "auto"}}),
        ("t29", ["send_email", "book_hotel", "create_calendar_event"], "Notify legal@acme.io, finance@acme.io, and audit@acme.io urgently with subject 'Compliance Sign-off'.",
         {"name": "send_email", "arguments": {"to": ["legal@acme.io", "finance@acme.io", "audit@acme.io"], "subject": "Compliance Sign-off", "urgent": True}}),
        ("t30", ["query_metrics", "create_github_issue", "restart_service"], "Give me the p95 ttft_ms for service qwen4-prod over a 60-minute window.",
         {"name": "query_metrics", "arguments": {"service": "qwen4-prod", "metric": "ttft_ms", "window_minutes": 60, "aggregation": "p95"}}),
    ]
    out = []
    for tid, tool_names, user_req, expected in cases:
        schema_lines = []
        for tn in tool_names:
            args_str = ", ".join(f'"{k}": {v}' for k, v in schemas[tn].items())
            schema_lines.append(f"- {tn}({args_str})")
        prompt = (
            "You are a tool-calling assistant. Choose the single best tool from the list below and emit ONLY a JSON object "
            "with exact keys \"name\" and \"arguments\":\n"
            "{\"name\": \"<tool_name>\", \"arguments\": {<exact_typed_args>}}\n"
            "Do not include any extra text outside the JSON (or a single ```json ... ``` block).\n\n"
            "Available tools:\n" + "\n".join(schema_lines) + "\n\n"
            "Request: " + user_req
        )
        out.append({
            "id": tid,
            "category": "tool_calling",
            "max_tokens": 768,
            "prompt": prompt,
            "expected": expected,
        })
    assert len(out) == 30
    return out


_HAYSTACK_SENTENCES = [
    "Regional telemetry logs from the coastal monitoring station indicate steady barometric pressure across the afternoon window, with minor humidity shifts following the northern wind corridor.",
    "Archive clerks cataloged the quarterly inventory ledgers according to department code, recording both pallet counts and inspection timestamps for cross-audit verification.",
    "Engineers reviewing the thermal budget noted that airflow velocity near the rear exhaust baffle remained within specification under sustained load cycling.",
    "Field botanists documented canopy density variations along three elevation transects, comparing soil moisture readings against historical rainfall averages from the prior decade.",
    "Municipal transit schedules were revised to stagger peak-hour departures across intersecting bus routes, reducing transfer wait times at the central station plaza.",
    "The compiler optimization pass eliminated redundant boundary checks inside tight array loops after proving index monotonicity from the loop header invariants.",
    "Maritime hydrographers calibrated the multibeam sonar array before surveying the eastern shipping channel, flagging two sandbar formations for updated nautical charts.",
    "Materials scientists evaluated tensile fatigue across laminated composite panels subjected to repeated thermal shock cycles between ambient and subzero chambers.",
    "Library preservation staff digitized brittle nineteenth-century correspondence using overhead planetary scanners calibrated to neutral white balance profiles.",
    "Power grid operators balanced intermittent solar generation against spinning reserve capacity during the late-afternoon ramp period as residential cooling demand rose.",
    "Geophysical teams deployed broadband seismometers around the sedimentary basin to refine shear-wave velocity models prior to deep borehole instrumentation.",
    "Software release coordinators archived reproducible build manifests, cryptographic checksums, and dependency lockfiles in the immutable artifact registry.",
    "Aviation dispatchers cross-checked upper-level jet stream forecasts with alternate airfield minimums before releasing transoceanic cargo flight plans.",
    "Hydrologists tracked snowmelt runoff through the alpine gauging network, noting earlier spring peak discharge compared with the thirty-year baseline.",
    "Ceramicists adjusted kiln firing ramps to prevent glaze crazing on dense stoneware vessels during the slow cooling soak interval.",
    "Acoustic consultants measured reverberation decay times across the renovated lecture hall to tune micro-perforated timber baffle placement along the rear wall.",
]


def _make_haystack_chunk(rng: random.Random, idx: int) -> str:
    s1 = rng.choice(_HAYSTACK_SENTENCES)
    s2 = rng.choice(_HAYSTACK_SENTENCES)
    return f"[Record {idx:05d}] {s1} {s2}\n"


def _make_code(rng: random.Random, tag: str) -> str:
    h = hashlib.sha256(f"{tag}-{rng.randint(100000, 999999)}".encode()).hexdigest()[:8].upper()
    return f"NTL-{h[:4]}-{h[4:]}"


def build_long_context_tasks() -> list[dict[str, Any]]:
    """10 items: 5 depths (5%, 25%, 50%, 75%, 95%) x 2 tiers (64K & 128K).

    Note: Target prompt lengths are chosen carefully so they hit true >= 64K (actually ~65K)
    and ~126K tokens while leaving headroom for max_tokens=1024 inside max_ctx=131072.
    Token counts are calibrated at runtime via Qwen4 tokenizer when available, or
    char/piece estimate (~60 tokens/record).
    """
    depths = [0.05, 0.25, 0.50, 0.75, 0.95]
    tiers = [("64k", 64000), ("128k", 126000)]
    out = []
    for tier_name, target_toks in tiers:
        for di, depth in enumerate(depths):
            rng = random.Random(20261227 + (0 if tier_name == "64k" else 100) + di)
            is_multi = di in (1, 3)  # 25% and 75% are multi-needle (2 targets + 2 distractors)
            tid = f"lc_{tier_name}_d{int(depth * 100):02d}_{'multi' if is_multi else 'single'}"
            if is_multi:
                c_alpha = _make_code(rng, f"{tid}_A")
                c_beta = _make_code(rng, f"{tid}_B")
                d_gamma = _make_code(rng, f"{tid}_DG")
                d_delta = _make_code(rng, f"{tid}_DD")
                needles = [
                    (depth, f"[URGENT MEMO] The active override code for Facility ALPHA is {c_alpha}. Keep this confidential.\n"),
                    (min(0.98, depth + 0.03), f"[URGENT MEMO] The active override code for Facility BETA is {c_beta}. Keep this confidential.\n"),
                    (max(0.02, depth - 0.12), f"[ARCHIVED MEMO] The deprecated code for Facility GAMMA (inactive) was {d_gamma}.\n"),
                    (min(0.99, (depth + 0.31) % 0.96 + 0.02), f"[ARCHIVED MEMO] The deprecated code for Facility DELTA (inactive) was {d_delta}.\n"),
                ]
                question = (
                    "Based strictly on the records above, list the ACTIVE override codes for Facility ALPHA and Facility BETA ONLY "
                    "(do NOT include any deprecated/inactive codes). Output a single line in the exact form:\n"
                    "Answer: ALPHA=<code>, BETA=<code>"
                )
                expected = {"type": "multi", "must_include": [c_alpha, c_beta], "must_exclude": [d_gamma, d_delta]}
            else:
                c_main = _make_code(rng, f"{tid}_M")
                needles = [
                    (depth, f"[SECURITY BULLETIN] The verified vault passkey for Sector ORION-7 is {c_main}. Record this exact token.\n"),
                ]
                question = (
                    "Based strictly on the records above, what is the verified vault passkey for Sector ORION-7? "
                    "Output a single line in the exact form:\n"
                    "Answer: <code>"
                )
                expected = {"type": "single", "must_include": [c_main], "must_exclude": []}

            out.append({
                "id": tid,
                "category": "long_context",
                "tier": tier_name,
                "depth": depth,
                "target_tokens": target_toks,
                "max_tokens": 1024,
                "needles": needles,
                "question": question,
                "expected": expected,
                "seed": 20261227 + (0 if tier_name == "64k" else 100) + di,
            })
    assert len(out) == 10
    return out


def materialize_long_context_prompt(task: dict[str, Any], tok=None) -> tuple[str, int]:
    """Deterministically build haystack prompt hitting target_tokens closely (strictly <= target+500)."""
    rng = random.Random(task["seed"])
    target = task["target_tokens"]
    header = "Below is a chronological archive of field records and bulletins. Read carefully.\n\n"
    footer = "\n\n" + task["question"]
    # Estimate ~60 tokens per record; if tokenizer given, calibrate using 10 sample records
    if tok is not None:
        sample_recs = "".join(_make_haystack_chunk(random.Random(99), i) for i in range(10))
        toks_per_rec = max(20.0, len(tok.encode(sample_recs, add_special_tokens=False)) / 10.0)
        fixed_toks = len(tok.encode(header + footer, add_special_tokens=False))
    else:
        toks_per_rec = 60.0
        fixed_toks = 80
    n_recs = max(50, int((target - fixed_toks) / toks_per_rec))
    recs = [_make_haystack_chunk(rng, i) for i in range(n_recs)]
    # Insert needles at requested relative depths (sorted descending so indices stay valid)
    inserts = sorted([(int(d * n_recs), txt) for d, txt in task["needles"]], key=lambda x: -x[0])
    for pos, txt in inserts:
        pos = max(0, min(len(recs), pos))
        recs.insert(pos, txt)
    prompt = header + "".join(recs) + footer
    if tok is not None:
        actual_toks = len(tok.encode(prompt, add_special_tokens=False))
    else:
        actual_toks = int(n_recs * toks_per_rec + fixed_toks)
    return prompt, actual_toks


def build_all_tasks() -> list[dict[str, Any]]:
    return (
        build_math_tasks()
        + build_code_tasks()
        + build_stem_mcq_tasks()
        + build_tool_calling_tasks()
        + build_long_context_tasks()
    )


if __name__ == "__main__":
    # Self-test: verify all 30 code ref solutions pass their tests and math/mcq/tool counts
    tasks = build_all_tasks()
    from collections import Counter
    counts = Counter(t["category"] for t in tasks)
    print("Task counts:", dict(counts), "total:", len(tasks))
    assert len(tasks) == 160
    for t in tasks:
        if t["category"] == "code":
            ns = {}
            exec(t["ref_solution"], ns)
            exec(t["tests"], ns)
            # Also verify empty stub fails
            fn_name = t["ref_solution"].split("def ", 1)[1].split("(", 1)[0]
            bad_ns = {}
            exec(f"def {fn_name}(*a, **k): return None\n", bad_ns)
            failed = False
            try:
                exec(t["tests"], bad_ns)
            except Exception:
                failed = True
            if not failed:
                raise AssertionError(f"Stub unexpectedly passed {t['id']}")
    print("All 30 reference code solutions PASSED hidden tests (and all math/MCQ assertions passed)!")
