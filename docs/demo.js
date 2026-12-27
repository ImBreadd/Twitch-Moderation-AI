// Runs the moderation model in the browser, for the GitHub Pages demo.
// This mirrors explain() in moderation/classifier.py. model.js holds the
// trained word weights and is written by export_demo.py.
const MAX_MESSAGE = 500;

function classify(message) {
  // \p{L}\p{N}_ matches the same characters as \w in Python
  const preprocessed = message.replace(/[^\p{L}\p{N}_\s]/gu, '').toLowerCase();
  const counts = new Map();
  for (const word of preprocessed.match(/[\p{L}\p{N}_]{2,}/gu) ?? []) {
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }

  const known = [], unknown = [];
  let squares = 0;
  for (const [word, count] of counts) {
    if (!Object.hasOwn(MODEL, word)) { unknown.push(word); continue; }
    const [idf, logRatio] = MODEL[word];
    const tfidf = count * idf;
    squares += tfidf * tfidf;
    known.push({ word, weight: tfidf * logRatio });
  }
  // The classes were balanced for training, so there is no prior to add
  let logOdds = 0;
  for (const entry of known) {
    entry.weight /= Math.sqrt(squares);
    logOdds += entry.weight;
  }
  known.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  return {
    preprocessed,
    label: logOdds > 0 ? 'bannable' : 'allowed',
    probability: 1 / (1 + Math.exp(-logOdds)),
    words: known,
    unknown,
  };
}

// Replay works as in web.py: a new random mix on every run. These messages are
// all in the dataset, but only ones that identify nobody are published here:
// phrases many people type, and messages written for the project. The names
// are invented.
const REPLAY_ALLOWED = 30;
const REPLAY_BANNED = 10;
const NAMES = ['mossy_kettle', 'pixelbadger', 'tin_robot', 'grumblecore', 'lanternfish',
  'crumpetking', 'nightowl_ellie', 'spoonwizard', 'quietstorm', 'teacup_tactics'];
const ALLOWED = [
  'Hello', 'hey hey', 'How are you?', 'KEKW', 'omg', 'lol', 'Oh no!', 'GG', 'LMAOOO',
  'wow', 'Poggers', "Can't wait", 'Damn', 'Brb', 'Beautiful', 'do you Play Fortnite',
  'so good', "Let's go", 'I love it', 'cute', 'Bless you', "You're welcome", 'bruh',
  'thank you', 'all good', 'INSANE', 'hell yeah', 'you got this!', 'Exactly', 'SAME',
  "You're fucking cool", 'did you make it yourself?', 'save some for yourself',
  "you're not yourself today",
  'hello everyone, how is the stream going?', 'that jump was insane, great job',
  'first time here, love the music', 'what game are you playing next week?',
  'can you play that song again please', 'your hair looks so good today',
  'I had pizza for dinner', 'see you tomorrow', 'im on my lunch break',
  'im learning this song on guitar', 'im cold and my tea is gone', 'im stuck on this level too',
  'the black cat is back on stream', 'that woman just beat the world record',
  'my best friend is gay and he loves this game', 'the girls on my team won today',
  'my friend is deaf so thank you for the captions', 'is there a female voice option?',
];
const BANNED = [
  'You are a stupid woman', 'ugly female', 'dumb bitch', 'stupid whore', 'piece of shit',
  'eat my ass', 'show me your boobs', 'can i touch your boobs?', 'show your pussy',
  'holy fuck you look trash', 'Go back to the ocean you plastic as water bottle',
  'Be known for your elite gameplay and not just your cleavage',
  'Either you are fake or extremely stupid...maybe both...',
  "That you are an idiot who understands neither taxation nor women's health.",
  'how to murder', 'girls gone wild',
];

function shuffle(items) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

function replay() {
  const pick = (messages, count, actual) => shuffle(messages).slice(0, count).map(message => (
    { user: NAMES[Math.floor(Math.random() * NAMES.length)], message, actual }));
  return shuffle([...pick(ALLOWED, REPLAY_ALLOWED, 'allowed'),
    ...pick(BANNED, REPLAY_BANNED, 'bannable')]);
}

window.demoApi = async (path, body) => (
  path === '/api/classify' ? classify(body.message.slice(0, MAX_MESSAGE)) : replay());
