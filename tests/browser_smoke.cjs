// Optional CPU-only browser test. Install playwright as a development dependency.
// LAB_URL is the private launch URL; it is never printed. No model or GPU calls.
const {chromium}=require('playwright');
(async()=>{
  if(!process.env.LAB_URL)throw Error('Set LAB_URL to the private local launch URL');
  const browser=await chromium.launch({headless:true,...(process.env.BROWSER_EXECUTABLE?{executablePath:process.env.BROWSER_EXECUTABLE}:{})});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1100}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(process.env.LAB_URL);
    await page.locator('#tasks button').nth(7).waitFor();
    if(await page.locator('#tasks button').count()!==8)throw Error('Missing tasks');
    await page.locator('#tasks button').nth(5).click();
    await page.locator('#start-cpu').click();
    await page.locator('.metric').first().waitFor();
    if(!(await page.locator('.metric').allTextContents()).join(' ').includes('114 / 256'))throw Error('Wrong archived totals');
    const download=page.waitForEvent('download');await page.locator('#download').click();await download;
    await page.setViewportSize({width:390,height:844});
    if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Mobile overflow');
    await page.reload();await page.locator('#history button').first().waitFor();
    if(errors.length)throw Error(errors.join('\n'));
    console.log('PASS: task selection, real CPU analysis, metrics, download, mobile layout, persistent history');
  }finally{await browser.close();}
})().catch(e=>{console.error(e.message);process.exit(1)});
