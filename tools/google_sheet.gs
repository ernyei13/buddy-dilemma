/**
 * Google Sheet backend for the Robot Dilemma study: receives one row per round from the app.
 *
 * Setup (once):
 *  1. Create a Google Sheet. Extensions > Apps Script. Replace the code with this file. Save.
 *  2. Optional but recommended: set TOKEN below to a random word, and run the app with the same
 *     value in PD_HRI_SHEET_TOKEN, so nobody else who finds the URL can add rows.
 *  3. Deploy > New deployment > type "Web app".
 *       Execute as: Me        Who has access: Anyone
 *     Authorize when asked. Copy the Web app URL (ends in /exec).
 *  4. Run the app with  PD_HRI_SHEET_URL=<that URL> uv run pd-hri ...
 *     The start screen shows "Google Sheet: connected" when it works.
 *
 * After editing this script: Deploy > Manage deployments > edit > Version: New version > Deploy
 * (the URL stays the same).
 *
 * Rows go to the tab named in the request ("rounds"), created on first use. The first row holds
 * the column names; new columns from a newer app version are added at the right.
 */

const TOKEN = ""; // same value as PD_HRI_SHEET_TOKEN; empty = no check

function doPost(e) {
  let body;
  try {
    body = JSON.parse(e.postData.contents);
  } catch (err) {
    return reply({ ok: false, error: "body is not JSON" });
  }
  if (TOKEN && body.token !== TOKEN) return reply({ ok: false, error: "wrong token" });
  if (body.ping) return reply({ ok: true });

  const lock = LockService.getScriptLock();
  lock.waitLock(20000); // one write at a time
  try {
    const book = SpreadsheetApp.getActiveSpreadsheet();
    const name = body.sheet || "rounds";
    const sheet = book.getSheetByName(name) || book.insertSheet(name);
    const fields = body.fields || Object.keys(body.row);

    let header = [];
    if (sheet.getLastRow() > 0) {
      header = sheet.getRange(1, 1, 1, sheet.getLastColumn()).getValues()[0].map(String);
    }
    const missing = fields.filter((f) => header.indexOf(f) < 0);
    if (missing.length) {
      sheet.getRange(1, header.length + 1, 1, missing.length).setValues([missing]);
      header = header.concat(missing);
      sheet.setFrozenRows(1);
    }
    const row = header.map((f) => (f in body.row && body.row[f] !== null ? body.row[f] : ""));
    sheet.appendRow(row);
    return reply({ ok: true });
  } catch (err) {
    return reply({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

// Opening the URL in a browser shows this: a quick check that the deployment works.
function doGet() {
  return reply({ ok: true, info: "Robot Dilemma sheet backend is running." });
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(
    ContentService.MimeType.JSON
  );
}
