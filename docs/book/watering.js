// 第 1 章只改变输出层的第一个权重。其余参数与手算图一致。
const lab = document.querySelector('.lab');
const weight = document.getElementById('weight');
const scores = document.getElementById('scores');

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function predict(dry, rain, w) {
  const upper = sigmoid(dry - 0.5 * rain);
  const lower = sigmoid(0.5 * rain);
  return sigmoid(w * upper - lower);
}

function showScores() {
  const w = weight.valueAsNumber;
  const a = predict(1, 2, w);
  const b = predict(0, 3, w);
  const loss = ((a - 1) ** 2 + b ** 2) / 4;
  const decision = value => value >= 0.5 ? '浇水' : '等待';
  scores.value = `w = ${w}　平均损失 ${loss.toFixed(4)}\n` +
    `甲　${a.toFixed(4)}　${decision(a)}（目标为浇水）\n` +
    `乙　${b.toFixed(4)}　${decision(b)}（目标为等待）`;
}

weight.addEventListener('input', showScores);
document.getElementById('reset').addEventListener('click', () => {
  weight.value = weight.defaultValue;
  showScores();
});
showScores();
lab.hidden = false;
