# waypoint-lab

Phòng thí nghiệm số học chính xác cho **căn chỉnh DNA gap-affine chính
xác bằng chứng chỉ (certificates)**: cắt tại điểm neo nội bộ được chứng
nhận, bao tile an toàn với gap đang mở, tách tại đoạn khớp bị dịch
chuyển, và co rút modulo chu kỳ cho tandem repeat. Theo Ian D'Ambrosio,
*Waypoint: Exact Gap-Affine DNA Alignment with a 10× Median Speedup
over BiWFA on a Mixed Long-Read Benchmark*
([arXiv:2612.29843v1](https://arxiv.org/abs/2612.29843v1),
nộp 18/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python, số học nguyên/`Fraction` chính
xác. Điểm số nguyên văn bài báo (Mục 1, phương trình (1)): khớp 0,
không khớp `x=4`, gap độ dài `L>0` tốn `G_single(L)=6+2L` hoặc
`G_dual(L)=min(6+2L, 24+L)`. DP Gotoh được đối chiếu với liệt kê toàn
bộ đường căn chỉnh; mỗi chứng chỉ được cài dạng analogue hữu hạn kiểm
chứng được và đo xem nó chứng nhận được bao nhiêu, tiết kiệm bao nhiêu
ô DP, và sụp ở chế độ nào.

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–8: điểm số (1), Định lý 1 điểm
neo nội bộ được chứng nhận với tiềm năng dư hướng (2)–(3) và cận chứng
nhân (4)–(5), Định lý 2 bao tile Gates với điều kiện bảo vệ (6), độ dốc
`alpha` (7), đích tile (8), bất đẳng thức prune (10)–(11), Định lý 3
tách đoạn khớp bị dịch chuyển, Định lý 4 co rút modulo chu kỳ với hai
lượt chạy dual-affine, Định lý 5 giới hạn portfolio/fallback, thiết lập
benchmark và sổ thua (loss ledger) Mục 7. Analogue rút gọn có ghi rõ:
pilot `U_z` mặc định là chi phí đoạn chính xác (bài báo dùng pilot khả
thi rẻ hơn), chứng chỉ band thay Gates đầy đủ bằng cận dưới hậu tố
sound (gap ròng bắt buộc + tín dụng K-mer vắng mặt), chứng chỉ plateau
thay tiềm năng bit-parallel bằng DP hạn chế chính xác, và tái dựng
cycle tìm bằng DP ell chính xác riêng. K trong analogue là 2–8 thay vì
11–13 của bài báo vì chuỗi chỉ dài hàng trăm.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 28 test
python3 benchmarks/bench_waypoint.py         # 15 bảng, ~100 giây
```

Không cần cài đặt; import trực tiếp `waypoint_lab.core`.

## Phát hiện chính (analogue chính xác trừ khi ghi khác)

- **Gotoh = liệt kê tuyệt đối**: 3.969 cặp bảng chữ nhị phân độ dài
  ≤5, cả single lẫn dual, 0 lệch, trên 2.683.337 đường căn chỉnh liệt
  kê. Điểm giao dual tại `L=18` (`G=42`); gap-run tối ưu ở phân kỳ
  15% có độ dài trung bình 1,13 và **không run nào chạm 18** — mảnh
  thứ hai của dual chỉ sống nhờ indel cấu trúc dài (tiết kiệm đúng
  `L-18` tại L=30/60/120: 12/42/102), khớp việc speedup dual của bài
  báo lớn hơn single nhiều lần trên long-read có indel lớn.
- **Cắt waypoint (Định lý 1) có K tối ưu nội tại**: n=120, phân kỳ 5%:
  K=2 không neo duy nhất nào (0/25 cặp có cắt), K=4 cắt 12/25 tiết
  kiệm còn 0,593 ô, K=8 cắt 25/25 còn 0,238 ô; ở phân kỳ 15% mọi K
  sụp (tốt nhất 3/25 tại K=6) vì neo duy nhất chết trước khi tín dụng
  chứng nhân tích đủ. Chọn neo bằng dãy con đơn điệu dài nhất thay
  tham lam gần như gấp đôi số cắt được chứng nhận tại K=4 (9,10 so
  5,92 trung bình) — bài báo nói "bất kỳ dãy con đơn điệu nào", lựa
  chọn đó không hề trung tính.
- **Chất lượng pilot là nút thắt, slack +4 thì không**: nới slack
  4→0→−4 tăng cắt trung bình 1,95→4,03→4,80 mà split vẫn tối ưu
  tuyệt đối trong mẫu; slack −20 mới vỡ (3/40 cặp split dưới tối ưu).
  Ngược lại pilot chéo rẻ làm cắt sụp 10/40→5/40 cặp, và pilot chính
  xác bị thổi phồng +8/đoạn giết **toàn bộ** chứng chỉ (0/40). Định
  giá hướng `e(j-i)` ở quy mô analogue làm hại hơn lợi (tắt đi: 17/40
  cặp có cắt so 10/40) — nó chỉ trả công khi lệch indel tích lũy lớn.
  Cận chứng nhân (4) chặt thường xuyên: slack tối thiểu 0, chạm biên
  29/40 (single) và 30/40 (dual) cặp.
- **Bao tile (Định lý 2)**: điều kiện bảo vệ (6) cấm `w=2` khi `k<2`
  (single) và `k<4` (dual); `alpha` bão hòa tại 8 cho `w=2` ở cả hai
  chế độ trong khi `w=1` tăng tuyến tính (single `4k-4`, dual `2k-4`)
  — khối lượng chứng nhân gấp đôi mua tín dụng tile nhưng trần độ dốc
  hướng không đổi. Tín dụng tile chạm trần `wL` ở 72/81 tile tandem
  repeat so 0/81 tile ngẫu nhiên: đúng chế độ bài báo ghi thua.
  Chứng chỉ biên band analogue bảo thủ hơn thực tế rất xa: band bán
  kính 2 đã chứa tối ưu ở 25/25 cặp (phân kỳ 10%) nhưng chứng chỉ chỉ
  xác nhận được 0/25; bán kính 16 (0,367 ô) mới chứng nhận 23/25.
  Khoảng cách "đã đúng" và "chứng minh được là đúng" là toàn bộ bài
  toán của Gates.
- **Tách đoạn dịch chuyển (Định lý 3)**: indel đối nghịch 25/25,
  10/40, 40/10 đều chứng nhận 25/25, split còn ~0,53 ô, biên
  restricted−cap trung bình 51–66. Nhưng indel đối nghịch 60/60 chỉ
  chứng nhận 9/25 và restricted−cap trung bình −4,4: đoạn khớp bị
  dịch quá xa thì alignment tránh đoạn khớp lại rẻ hơn split qua nó,
  chứng chỉ từ chối đúng lúc — analogue của các cặp skewed-indel trong
  sổ thua.
- **Co rút chu kỳ (Định lý 4)**: cách đọc nguyên văn phí nhảy xóa
  (mỗi nhảy ngắn trả `6+(2-e)d`) vẫn là cận dưới hợp lệ — rút ngắn mỗi
  deletion run đi bội của `p` không đổi residue lẫn chữ chéo nhờ tính
  chu kỳ — và chặt hơn hẳn bản nới lỏng miễn phí mở gap (single: khe
  opt−lower trung bình 1,55 so 6,25; tái dựng 39/58 so 14/57). Nhưng
  dual-affine gần như luôn từ chối: khe trung bình ~23, tái dựng 0/55,
  vì lượt `run(1)` yếu tới mức điều kiện bỏ qua `run(2)`
  (`lower(1) < 2(n-m)+6`) kích hoạt 53/60 lần và cận trả về không đủ
  chặt để tái dựng. Tandem chính xác single tái dựng tuyệt đối mọi
  chu kỳ thử (p=1,3,7,12), dual không lần nào. Điều kiện `n>m` là chịu
  lực: n=m alignment tối ưu có thể không có deletion nào và trạng
  thái cuối flag=1 ép phí thừa, nên kernel phải decline.
- **Chế độ cấu trúc làm chứng chỉ từ chối, khớp sổ thua**: đảo tandem
  repeat và indel lệch cực đoan 0/10 cặp có cắt waypoint, phân kỳ hỗn
  hợp 3/10, trong khi plain 5% là 7/10 còn 0,390 ô — cùng thứ tự bài
  báo đo được trên long-read cấu trúc (median speedup 0,82×/0,96× so
  >10× trên pool thường). Thể tích wavefront `H≤s` tăng 0,02→0,34
  phần lưới khi phân kỳ 1%→15% tại n=400 (bậc hai quay lại khi
  `s=Theta(n)`), nhưng độ trải H trong band bán kính 7 chỉ ≤30 ở mọi
  quy mô thử, xa dưới ngưỡng wrap 256 của sweep residue 8-bit: band
  hẹp chính là thứ giữ số học modulo an toàn.
- **Portfolio (Định lý 5)**: round-robin k engine tỉ số worst-case
  đúng k (k=1,2,3,5 kiểm chứng mô phỏng đối thủ), và restart hoàn
  toàn sau probe tốn P>0 luôn thua fallback của chính nó — không có
  chiến lược "thử nhanh rồi fallback" nào thắng tuyệt đối mọi cặp,
  nên sổ thua công khai của bài báo là cấu trúc bắt buộc chứ không
  phải khiêm tốn.

## English summary

Exact finite analogue of Waypoint's four gap-affine alignment
certificates (arXiv:2612.29843v1): Gotoh DP verified against brute-force
path enumeration, certified interior waypoint cuts (Theorem 1),
tile-envelope guards and slope (Theorem 2, eqs. (6)–(7)) plus a sound
band-frontier certificate, displaced-run splits (Theorem 3) via exact
restricted DP, modulo-period contraction (Theorem 4) with literal vs
opening-waiver deletion charges, and the portfolio lower bound
(Theorem 5). Findings: an interior optimal witness length K that
collapses at 15% divergence; pilot quality, not the +4 slack, is the
binding constraint on certified cuts; LIS anchor selection nearly
doubles certified cuts over greedy; tile credit saturates on tandem
repeats (72/81 tiles at cap vs 0/81 random); the band is already exact
long before any frontier certificate can prove it; literal cycle
charges are a valid and much tighter lower bound than the waiver
relaxation, yet dual-affine contraction almost always declines
(0/55 reconstructions); structured regimes (tandem islands, skewed
indels) make certificates decline exactly as in the paper's loss
ledger. Standard library only; 28 tests, 15 benchmark tables.
