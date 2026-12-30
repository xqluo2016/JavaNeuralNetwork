// Pages 发布 docs 目录。离线阅读时仍使用仓库内的相对路径。
if (location.hostname === 'xqluo2016.github.io') {
  const repo = 'https://github.com/xqluo2016/JavaNeuralNetwork/';
  for (const link of document.querySelectorAll('a[href^="../"]')) {
    const path = link.getAttribute('href').replace(/^\.\.\/\.\.\//, '').replace(/^\.\.\//, 'docs/');
    const view = path === 'src/main/resources' ? 'tree' : 'blob';
    link.href = repo + view + '/master/' + path;
  }
}
