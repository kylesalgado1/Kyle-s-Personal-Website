// ============================================================================================================
//  YOUR WEBSITE CONTENT: fill this file in.
// ============================================================================================================
//  Everything the title screen, the 3D menu and the four sections (Portfolio, Experience, Education, Info) show
//  comes from here. Edit the text between the quotes, save, and reload the page (no build step).
//
//  Images: put your files in  kylemodel/web/content/  (jpg, png, webp, svg, gif) and write their path as
//  'content/your-file.jpg'. The placeholder-*.svg files there are stand-ins: replace the paths below with your own.
//  A path that does not load shows a dashed box naming the missing file, so typos are easy to spot.
//
//  Rules of thumb:
//    * Text in quotes: 'like this'. An apostrophe inside it needs a backslash ('Kyle\'s') or use double quotes ("Kyle's").
//    * Lists are [ ... ] with a comma after every item. Add an entry by copying a whole { ... } block.
//    * Leave a field as '' (or delete the line) to hide it. An empty list [] hides that part too.
//    * links: { label: 'GitHub', url: 'https://...' }. Mail: url: 'mailto:you@example.com'. A PDF in content/: 'content/resume.pdf'.
//
//  Testing: open  http://localhost:5180/kylemodel/web/#portfolio  (or #experience, #education, #info, #menu) to
//  jump straight to a section after loading.
// ============================================================================================================

export default {
  // ---------------------------------------------------------------- title screen (click it to open the menu)
  title: {
    name: 'Kyle Salgado',
    tagline: 'Computer Science Student',
    hint: 'Click to explore',          // the small line under the title
  },

  // ---------------------------------------------------------------- the 3D menu (order = order on screen)
  // id must stay one of: portfolio, experience, education, info. Change label to rename a button.
  menu: [
    { id: 'portfolio', label: 'Portfolio' },
    { id: 'experience', label: 'Experience' },
    { id: 'education', label: 'Education' },
    { id: 'info', label: 'Info' },
  ],

  // ---------------------------------------------------------------- Portfolio: one { ... } block per project
  portfolio: {
    intro: 'A few things I have built. Replace this line with a one-sentence summary of your work.',
    projects: [
      {
        title: 'Project One',
        subtitle: 'Full-stack web app',                      // short line under the title
        dates: '2026',
        description: 'Two or three sentences: what it does, why you built it, and what you are proud of. '
          + 'Long text can be split with + like this.',
        highlights: [                                       // bullet points (optional)
          'Built X with Y, which made Z 3x faster',
          'Used by N people / won an award / shipped to production',
        ],
        tags: ['JavaScript', 'three.js', 'Node.js'],       // shown as chips
        images: ['content/placeholder-project.svg'],        // first image = cover; click any image to enlarge
        links: [
          { label: 'GitHub', url: 'https://github.com/' },
          { label: 'Live demo', url: '' },                   // url '' hides the button
        ],
      },
      {
        title: 'Project Two',
        subtitle: 'Machine learning experiment',
        dates: '2025',
        description: 'Describe the problem, your approach and the result.',
        highlights: [],
        tags: ['Python', 'PyTorch'],
        images: ['content/placeholder-project.svg', 'content/placeholder-wide.svg'],
        links: [{ label: 'GitHub', url: 'https://github.com/' }],
      },
      {
        title: 'Project Three',
        subtitle: 'Mobile game',
        dates: '2025',
        description: 'Another project. Delete this whole block (from { to },) if you do not need it.',
        highlights: [],
        tags: ['C#', 'Unity'],
        images: ['content/placeholder-project.svg'],
        links: [],
      },
    ],
  },

  // ---------------------------------------------------------------- Experience: one block per job / role (newest first)
  experience: {
    intro: '',
    jobs: [
      {
        role: 'Software Engineering Intern',
        organization: 'Company Name',
        location: 'City, State',
        dates: 'Jun 2026 – Aug 2026',
        logo: 'content/placeholder-logo.svg',
        points: [
          'What you built or improved, with a number if you have one',
          'Tools / languages you used',
          'Impact: who used it, what changed',
        ],
        tags: ['Java', 'AWS'],
        links: [],
      },
      {
        role: 'Teaching Assistant',
        organization: 'University Name, CS Department',
        location: 'City, State',
        dates: 'Jan 2026 – Present',
        logo: 'content/placeholder-logo.svg',
        points: ['Led weekly lab sections for N students', 'Held office hours for Data Structures'],
        tags: [],
        links: [],
      },
    ],
  },

  // ---------------------------------------------------------------- Education: one block per school
  education: {
    intro: '',
    schools: [
      {
        school: 'University Name',
        degree: 'B.S. in Computer Science',
        location: 'City, State',
        dates: 'Aug 2024 – May 2028 (expected)',
        gpa: '',                                            // e.g. 'GPA 3.8 / 4.0' ('' hides it)
        logo: 'content/placeholder-logo.svg',
        coursework: ['Data Structures', 'Algorithms', 'Computer Architecture', 'Operating Systems', 'Linear Algebra'],
        points: ['Dean\'s List (Fall 2025, Spring 2026)', 'Member of the ACM chapter / a club / a hackathon team'],
        links: [],
      },
    ],
  },

  // ---------------------------------------------------------------- Info: about you and how to reach you
  info: {
    photo: 'content/placeholder-portrait.svg',
    headline: 'Hi, I\'m Kyle.',
    about: [                                                // one string per paragraph
      'A short introduction: what you study, what you like building, and what you are looking for '
        + '(internships, research, collaborations).',
      'A second paragraph about your interests outside of code, if you like.',
    ],
    details: [                                              // small label / value rows
      { label: 'Location', value: 'City, State' },
      { label: 'Email', value: 'you@example.com', url: 'mailto:you@example.com' },
      { label: 'Looking for', value: 'Summer 2027 internships' },
    ],
    skills: [                                               // groups of chips
      { group: 'Languages', items: ['Python', 'JavaScript', 'Java', 'C++'] },
      { group: 'Tools', items: ['Git', 'Blender', 'three.js', 'Linux'] },
    ],
    links: [
      { label: 'GitHub', url: 'https://github.com/' },
      { label: 'LinkedIn', url: 'https://www.linkedin.com/' },
      { label: 'Resume (PDF)', url: '' },                   // e.g. 'content/resume.pdf' once you add the file
    ],
  },

  // ---------------------------------------------------------------- look (optional)
  theme: {
    accent: '#ffd1ec',             // highlights, chips, focus rings
    // a font installed on the computer, or loaded by you in index.html; the default is Avenir Next (Macs and iPhones alike)
    font: '',
  },
};
