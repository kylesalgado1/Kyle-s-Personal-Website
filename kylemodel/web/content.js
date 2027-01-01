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
    intro: 'TODO: one-sentence summary of my work.',
    projects: [
      {
        title: 'Red Static',
        subtitle: 'Co-op survival horror game on Roblox',
        dates: 'Dec 2026',
        description: 'A multiplayer survival horror game for one to four players featuring procedurally generated environments, intelligent enemies and cooperative puzzles. Players must share clues, rescue teammates and escape while avoiding enemies that react to their movements and flashlights.',
        highlights: [
          'Built a procedural level generation system featuring 10 environments, 40 puzzle templates and a dynamically generated final labyrinth.',
          'Developed a 23-state enemy AI system that uses visual detection, sound recognition and graph-based pathfinding to track players through randomized environments.',
          'Implemented multiplayer networking, persistent player data, in-game purchases and owner-exclusive management tools with server-side validation and duplicate purchase protection.',
          'Directed AI coding tools and verified functionality through 766 passing unit tests and 15,760 simulated runs, with zero unreachable exits or unsolvable puzzles detected.',
        ],
        tags: ['Luau', 'Roblox Studio', 'Python', 'NumPy', 'Bash', 'Rojo', 'Lune', 'Git', 'OpenAI Codex'],
        images: ['content/red-static-cover.webp', 'content/red-static-gameplay.webp'],
        links: [{ label: 'Play on Roblox', url: 'https://www.roblox.com/games/85115516903535/Red-Static' }],
      },
      {
        title: 'Bowling Simulator with AI Maintenance Assistant',
        subtitle: 'Lane simulator and repair assistant',
        dates: 'Nov 2026 – Dec 2026',
        description: 'A 3D simulator of four bowling lanes with working pinsetters, paired with a RAG assistant that answers repair questions from manuals, live sensor data and machine history.',
        highlights: [
          'Developed a RAG assistant that answers repair questions from official manuals, live sensor data and machine history, checking every statement against its source.',
          'Improved answer accuracy from 59% to 91% on a 120-question AI-graded benchmark, then scored 97% (116 of 119) on new questions.',
          'Built a 3D simulator of four bowling lanes with working pinsetters, about 1,000 moving physics bodies at 120 updates per second, and 47 simulated machine faults.',
          'Directed AI coding tools and verified the work with more than 2,200 automated tests.',
        ],
        tags: ['Python', 'FastAPI', 'Claude API', 'PostgreSQL', 'pgvector', 'Docker', 'C++', 'Rust', 'Godot', 'Blender', 'Claude Code'],
        images: ['content/bowling-simulator.webp'],
        links: [],
      },
      {
        title: 'Wait It Out',
        subtitle: 'iOS commute planner',
        dates: 'Aug 2026 – Dec 2026',
        description: 'An iOS app for planning commutes around scheduled activities and my preferred arrival time.',
        highlights: [
          'Developed an iOS interface for planning commutes on scheduled activities and the user\'s preferred arrival time.',
          'Designed calendar, map, and departure forecast workflows to help users compare travel options and plan to leave.',
          'Collaborated with backend teammates to set up the integration of TomTom traffic data and smart departure notifications.',
          'Used Blender to make 2D animated assets for the project, including a soft blinking effect for the traffic lights and a mini car as the location puck on the bird\'s-eye view.',
        ],
        tags: ['Claude Code', 'Python', 'Swift', 'SwiftUI', 'Blender'],
        images: ['content/wait-it-out.webp'],
        links: [],
      },
      {
        title: 'Academic AI Advisor',
        subtitle: 'Degree planning web app',
        dates: 'May 2026 – Dec 2026',
        description: 'An academic planning application that helps students look up degree requirements, log course completion and organize roadmaps for their track.',
        highlights: [
          'Developed an academic planning application that helps students look up degree requirements, log course completion, and organize roadmaps based on the student\'s track.',
          'Implemented prerequisite validation with dependency tracking to look up blocked courses and update eligibility as the student completes courses.',
          'Built an interactive course roadmap with visual indicators and what-if planning to explore different major pathways.',
          'Implemented FastAPI that interacts with the roadmap and helps users understand prerequisites based on major, general education, and graduation requirements.',
        ],
        tags: ['Claude Code', 'Python', 'PostgreSQL', 'JavaScript', 'React', 'FastAPI'],
        images: ['content/academic-advisor.webp'],
        links: [{ label: 'Live site', url: 'https://34-217-217-249.sslip.io' }],
      },
    ],
  },

  // ---------------------------------------------------------------- Experience: one block per job / role (newest first)
  experience: {
    intro: '',
    jobs: [
      {
        role: 'Bowling Associate',
        organization: 'Round1 Bowling & Arcade',
        location: 'Roseville, CA',
        dates: 'Aug 2026 – Present',
        logo: 'content/round1-logo.png',
        points: [
          'Manage party hosting and guest services during peak hours, applying cross-training from the Concord location.',
        ],
        tags: [],
        links: [],
      },
      {
        role: 'Amusement Associate',
        organization: 'Round1 Bowling & Arcade',
        location: 'Concord, CA',
        dates: 'Jul 2026 – Aug 2026',
        logo: 'content/round1-logo.png',
        points: [
          'Managed prize inventory across claw crane machines by vendor and size to maintain fill rates; cross-trained on party bookings and food & beverage service (California RBS certified).',
        ],
        tags: [],
        links: [],
      },
      {
        role: 'Bowling Associate',
        organization: 'Round1 Bowling & Arcade',
        location: 'Concord, CA',
        dates: 'Jul 2025 – Jul 2026',
        logo: 'content/round1-logo.png',
        points: [
          'Diagnosed and resolved pinsetter faults (misaligned pins, elevator jams), restoring lane availability during peak hours.',
          'Rebuilt a food-order template last revised in 2019, adding party time, location, and add-on fields; adopted for ongoing party bookings.',
          'Coordinated party bookings from planning through execution, answering location-specific package and promotion questions daily.',
        ],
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
        school: 'California State University, Sacramento',
        degree: 'B.S. in Computer Science',
        location: 'Sacramento, CA',
        dates: 'Aug 2022 – Dec 2028',
        gpa: '',                                            // e.g. 'GPA 3.8 / 4.0' ('' hides it)
        logo: 'content/sac-state-logo.png',
        coursework: ['Data Structures', 'Computer Software Engineering', 'Computer Architecture', 'Unix Systems', 'Calculus I', 'Calculus II', 'Statistics and Probability', 'Linear Algebra'],
        points: [],

        links: [],
      },
    ],
  },

  // ---------------------------------------------------------------- Info: about you and how to reach you
  info: {
    photo: 'content/info-photo.jpg',
    headline: 'Hi! I\'m Kyle Salgado - Computer Science Student',
    about: [                                                // one string per paragraph
      'Computer Science student at California State University, Sacramento, building software that solves real-world problems with AI. Projects emphasize reliable data collection, edge-case handling, and consistent high-quality output. Started with Java and now works in Python, C++, and SQL, using Claude Code to accelerate development. Seeking a software or AI engineering internship.',
      'My interests are hiking, driving around, playing League of Legends, and learning new languages like Spanish and Mandarin Chinese.',
    ],
    details: [                                              // small label / value rows
      { label: 'Location', value: 'Vallejo, CA' },
      { label: 'Email', value: 'kyle.salgado1@gmail.com', url: 'mailto:kyle.salgado1@gmail.com' },
      { label: 'Looking for', value: 'Summer 2027 internships' },
    ],
    skills: [                                               // groups of chips
      { group: 'Languages', items: ['Python', 'Swift', 'JavaScript', 'HTML', 'CSS', 'SQL'] },
      { group: 'Tools', items: ['Claude Code', 'SwiftUI', 'React', 'PostgreSQL', 'Blender', 'FastAPI'] },
    ],
    links: [
      { label: 'GitHub', url: 'https://github.com/kylesalgado1' },
      { label: 'LinkedIn', url: 'https://www.linkedin.com/in/kyle-salgado-30a700249/' },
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
