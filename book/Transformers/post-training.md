---
titolo_ricerca: "Post-training: instruction tuning, LoRA, RLHF e DPO"
descrizione: "Come si passa da un modello pre-addestrato a un assistente che
  segue le istruzioni: instruction tuning, LoRA, RLHF, DPO e ragionamento a
  inferenza."
---
# Dopo il pre-addestramento: istruzioni, preferenze, allineamento

Chiedi a un modello *solo* pre-addestrato: «Scrivi una poesia sul mare». Una
risposta del tutto plausibile è: «disse la maestra alla classe, richiudendo il
registro». Il modello non ti sta prendendo in giro: ha trattato la tua
richiesta come la battuta di un personaggio dentro un racconto, e ne ha scritto
il seguito. La sua risposta non è un errore, perché il compito che gli abbiamo
insegnato è proprio questo: un modello pre-addestrato completa il testo nel
modo più probabile, e sul web una frase come quella compare più spesso in mezzo
a una scena di scuola che in cima a una poesia. GPT-3
{cite}`brown2020language` era appunto un completatore: straordinariamente
abile nel proseguire qualunque testo, ma senza la minima nozione di che cosa
significhi *rispondere* a qualcuno.

Il salto che tutti hanno percepito fra GPT-3 (2020) e ChatGPT (novembre 2022)
non dipende dalla dimensione del modello, o almeno non soltanto da quella:
viene dal **post-training**, una seconda fase di addestramento, molto più breve
e mirata, che trasforma il completatore in un assistente. La prova più chiara
viene dall'articolo su InstructGPT {cite}`ouyang2022training`, il modello che
ha preceduto ChatGPT. Nel giudizio di valutatori umani, le risposte di un
modello da 1,3 miliardi di parametri passato per il post-training erano
*preferite* a quelle di GPT-3, che ha 175 miliardi di parametri ed è più di
cento volte più grande.

Il confronto, però, riguardava le richieste che arrivavano all'interfaccia
pubblica, cioè lo stesso tipo di istruzioni su cui il modello piccolo era stato
rifinito; su altri banchi di prova il modello più grande resta in vantaggio. La
tesi dell'articolo è già nella sua prima riga: rendere un modello più grande
non lo rende, di per sé, più capace di seguire le intenzioni di chi lo usa.

La procedura, schematizzata in {numref}`fig-post-training-pipeline`, ha due
fasi principali. Nella prima, l’*instruction tuning*, il modello impara il
formato delle risposte da esempi svolti. Nella seconda, l'apprendimento dalle
preferenze, i giudizi delle persone affinano le risposte per due strade:
l'RLHF, che passa per un modello addestrato a dare voti, e la DPO, che fa a
meno di quel modello. Prima delle preferenze, però, bisogna risolvere un
problema di memoria: come rifinire un modello quando aggiornarne tutti i
parametri richiede più memoria di quella disponibile, e la soluzione è LoRA.
Infine c'è un terzo modo, più recente, di migliorare le risposte: spendere più
calcolo *al momento della risposta*, facendo «ragionare» il modello prima che
la produca.

```{figure} ../figures/post-training-pipeline.svg
:name: fig-post-training-pipeline
:alt: "Il pre-addestramento a monte, poi le due mosse del post-training: SFT su coppie istruzione-risposta, e apprendimento dalle preferenze umane con reward model e PPO sotto vincolo KL, fino al modello assistente finale; una freccia tratteggiata indica la DPO come via diretta che salta il reward model."
:width: 100%

Dal completatore all'assistente, in due fasi. Prima l'addestramento sugli
esempi svolti (in sigla SFT, *supervised fine-tuning*), poi l'apprendimento dai
giudizi delle persone. Questo passa per un modello addestrato apposta a dare i
voti, il reward model, e per il rinforzo con PPO (l'algoritmo del capitolo sul
Deep Reinforcement Learning), in cui la penalità KL tiene il modello vicino al
punto di partenza; oppure salta il reward model con la DPO.
```

## Studiare gli esempi svolti: l'instruction tuning

```{figure} ../figures/instruction-tuning.svg
:name: fig-instruction-tuning
:alt: "Lo stesso prompt dato a due modelli. Il modello base lo prosegue come farebbe un testo trovato sul web, generando altre domande simili invece di rispondere. Il modello dopo instruction tuning lo interpreta come una consegna ed esegue, producendo la risposta richiesta."
:width: 96%

Lo stesso prompt produce due comportamenti diversi. Il modello base non sa meno
dell'altro: fa ciò per cui era stato addestrato, cioè proseguire il testo.
L'instruction tuning gli insegna che quel testo era una consegna da eseguire.
```

La differenza mostrata in {numref}`fig-instruction-tuning` è proprio quella su
cui lavora il post-training: [un modello che completa e un assistente che
esegue sanno quasi le stesse cose, e si distinguono soprattutto per come
interpretano la richiesta]{.pt-matita}. È la cosiddetta **ipotesi
dell'allineamento superficiale** (*superficial alignment hypothesis*)
{cite}`zhou2023lima`.

Il primo passo si chiama **SFT** (*supervised fine-tuning*), o *instruction
tuning*. Si raccoglie un dataset di coppie (istruzione, risposta) scritte da
persone: ad esempio «Riassumi questo articolo» seguita da un buon riassunto,
oppure «Traduci in inglese: il gatto nero salta sul muro» seguita da *«The
black cat jumps on the wall»*. Su questi esempi si prosegue poi l'addestramento
del modello, con la stessa tecnica del pre-addestramento.

`````{tab} Elementare

Un apprendista ha passato dieci anni a leggere *tutta* la biblioteca del suo
settore: manuali, riviste, verbali, romanzi. Sa moltissimo, ma nessuno gli ha
mai mostrato come si svolge il lavoro vero. Se gli fai una domanda, ti recita
il seguito più probabile della tua frase, come un'eco istruita.

L'instruction tuning è il suo tirocinio. Gli mettiamo davanti una decina di
migliaia di compiti già svolti bene, ciascuno fatto della domanda di un cliente
con accanto la risposta di un professionista esperto, e lui li studia uno per
uno. Sul mondo non impara quasi nulla di nuovo, perché lo aveva già letto in
biblioteca. Impara invece il formato: davanti a un'istruzione non si prosegue
il testo, si esegue ciò che chiede. Lo si corregge soltanto sulla parte che
spetta a lui, la risposta: la richiesta del cliente la legge, ma nessuno gli
chiede di saperla ripetere a memoria.

Il tirocinio è sorprendentemente breve: migliaia di esempi, contro i miliardi
di frasi della biblioteca, e a volte ne bastano mille scelti bene. Basta così
poco perché il tirocinio non aggiunge sapere, ma orienta quello che
l'apprendista ha già.

Il tirocinio ha però un limite preciso: l'apprendista impara a imitare i
compiti svolti, non a distinguere un lavoro eccellente da uno appena
accettabile, perché nessuno gli ha mai mostrato due risposte indicandogli quale
delle due è migliore. Per moltissime richieste, come la poesia sul mare, non
esiste nemmeno *la* risposta giusta da fargli copiare. C'è poi un rischio: se
fra i compiti svolti ci sono fatti che in biblioteca non aveva mai letto, li
impara a fatica, e imparandoli prende l'abitudine di rispondere con sicurezza
anche su ciò che non sa.

`````

`````{tab} Superiore

Sia $\mathcal{D}_{\text{SFT}} = \{(x^{(i)}, y^{(i)})\}$ un dataset di coppie
istruzione–risposta. La SFT minimizza la stessa cross-entropia autoregressiva
del pre-addestramento, calcolata però sui soli token della risposta:

$$
\mathcal{L}_{\text{SFT}}(\theta) =
-\frac{1}{M}\sum_{(x,y)\in\mathcal{D}_{\text{SFT}}} \sum_{t=1}^{|y|}
\log \pi_\theta\big(y_t \mid x,\, y_{<t}\big),
\qquad M = \sum_{(x,y)\in\mathcal{D}_{\text{SFT}}} |y|,
$$

dove $\pi_\theta$ è il modello di linguaggio con parametri $\theta$, $x$ è
l'istruzione (il *prompt*), $y_t$ è il $t$-esimo token della risposta,
$y_{<t}$ sono i token che lo precedono e $M$ è il numero totale di token di
risposta. La loss è la cross-entropia media per token, la stessa che
`F.cross_entropy` calcola sui token non mascherati. Scriverla come somma
anziché come media la moltiplica soltanto per una costante, che però si
riflette sul learning rate efficace.

In pratica i token del prompt si *mascherano* nella loss: il modello li legge,
ma non viene penalizzato su di essi, perché lo scopo è insegnargli a generare
risposte, non domande. La quantità di dati necessaria è minima rispetto al
pre-addestramento: per InstructGPT bastarono circa 13 000 dimostrazioni scritte
da annotatori {cite}`ouyang2022training`, e LIMA {cite}`zhou2023lima` rifinisce
un modello da 65 miliardi di parametri con mille esempi scelti con cura, senza
reinforcement learning. Su questo risultato i suoi autori fondano
l’*ipotesi dell'allineamento superficiale*: conoscenze e capacità si imparano
quasi del tutto nel pre-addestramento, e l'allineamento insegna quale
sottodistribuzione di formati usare.

Per contro, insegnare fatti nuovi con la SFT funziona male: gli esempi che
introducono conoscenza nuova si imparano più lentamente di quelli coerenti con
ciò che il modello sa e, una volta imparati, aumentano linearmente la sua
tendenza ad allucinare {cite}`gekhman2024newknowledge`. Il limite strutturale è
quello di ogni *behaviour cloning*: il modello impara a imitare le
dimostrazioni, non a distinguere una risposta eccellente da una mediocre, e per
molte richieste («scrivi una poesia sul mare») non esiste *la* risposta giusta
da fargli copiare.

`````

La SFT insegna dunque a imitare risposte esemplari, ma non a distinguere una
risposta buona da una migliore. Per andare oltre serve un'osservazione quasi
banale: per una persona giudicare è più facile che scrivere. Pochi di noi
saprebbero comporre una bella poesia sul mare, ma quasi tutti, davanti a due
poesie, sanno dire quale preferiscono. Su questa asimmetria è costruito il
post-training moderno.

## Adattare senza riaddestrare tutto: LoRA

Prima di passare ai giudizi bisogna affrontare un problema pratico, che la SFT
e i metodi successivi danno per risolto. Rifinire un modello significa
aggiornarne i parametri, e l'aggiornamento richiede molta memoria.

Consideriamo un modello «da sette miliardi», cioè con sette miliardi di
parametri. Mentre il modello impara, ogni parametro si conserva nel formato a
32 bit e occupa quattro byte: servono 28 GB soltanto per tenere in memoria il
modello così com'è. Per addestrarlo con l'ottimizzatore Adam servono
altre tre copie della stessa dimensione. La prima è il gradiente, che indica di
quanto e in quale direzione andrebbe corretto ogni parametro. Le altre sono le
due medie mobili di Adam: una tiene traccia delle correzioni recenti (la
direzione in cui ci si sta muovendo), l'altra del loro quadrato (l'ampiezza
delle correzioni su ciascun parametro). Insieme, queste medie indicano quali
parametri correggere con decisione e quali con prudenza.

In tutto le copie sono quattro, cioè 16 byte per parametro, e la memoria
necessaria è di $7 \times 10^9 \times 16 = 112$ GB, a cui vanno ancora aggiunte
le attivazioni.

Tutta questa memoria deve trovarsi sulle schede grafiche, e non sul disco, dove
cento gigabyte sarebbero pochi. Una scheda da centro di calcolo come la H100 ne
ha 80, la H200 141, e le schede di consumo ne hanno molti meno. Fuori dai
centri di calcolo, quindi, quasi nessuno può permettersi di addestrare in
questo modo un modello che pure, in questo campo, è fra i piccoli.

```{figure} ../figures/lora-fine-tuning-efficiente.svg
:name: fig-lora
:alt: "Schema di LoRA: la matrice dei pesi pre-addestrati W con zero resta congelata e riceve l'ingresso; accanto a essa due matrici piccole e addestrabili, A di forma rho per k e B di forma d per rho, formano un percorso parallelo a basso rango, con rho molto minore di d e di k. Le uscite dei due rami si sommano prima di proseguire. Solo A e B ricevono gradiente."
:width: 78%

LoRA lascia intatta la matrice dei pesi già appresi e le affianca, in
parallelo, due matrici strette. Nel disegno $\mathbf{W}_0$ è la matrice
congelata, con $d$ righe e $k$ colonne, mentre $\mathbf{A}$ ($\rho \times k$) e
$\mathbf{B}$ ($d \times \rho$) sono le due matrici strette; il rango $\rho$,
molto più piccolo di $d$ e di $k$, è lo spessore del collo di bottiglia. Si
addestrano soltanto $\mathbf{A}$ e $\mathbf{B}$.
```

La forma di {numref}`fig-lora` spiega anche perché l'adattamento si possa
*staccare* dal modello. Se tutto ciò che il modello impara sta nelle due
matrici strette, e quella grande resta identica, un adattamento è un file
piccolo che si aggiunge o si toglie: lo stesso modello base può allora svolgere
compiti diversi cambiando soltanto il ramo laterale.

`````{tab} Elementare

Un architetto che deve cambiare dieci dettagli di una pianta già disegnata non
la ridisegna: appoggia sul foglio un lucido e disegna lì le modifiche, mentre la
pianta sottostante resta intatta.

Anche dentro la rete c'è una pianta di questo tipo. I numeri della rete sono
disposti in tabelle, con righe e colonne come un foglio di calcolo (in
matematica si chiamano *matrici*), e una sola tabella può avere quattromila
righe e quattromila colonne, cioè sedici milioni di caselle. Riscrivere tutte
le caselle per adattare il modello a un compito nuovo è fuori portata, ed è per
questo che serve il lucido.

**LoRA** (*Low-Rank Adaptation*) {cite}`hu2022lora` nasce da una regolarità
che si nota guardando il lucido in controluce. Le correzioni da fare sono
sempre lo stesso piccolo gruppo, ripetuto in vari punti e con intensità
diverse: ogni riga del lucido si ottiene mescolando, in dosi variabili, poche
righe di partenza. Di conseguenza [il lucido non ha tutte le sue righe da
imparare: ha le poche righe di partenza, più qualche dose per riga]{.pt-matita}.

Un esempio piccolo mostra come funziona. Prendiamo una riga di partenza, $(4,
5, 6)$, e una colonna di dosi, $(1, 2, 3)$. Moltiplicate nel modo standard,
cioè con il prodotto di matrici della {doc}`sezione di algebra
lineare </Matematica/algebra-lineare>`, danno una tabella tre per tre con le
righe $(4, 5, 6)$, $(8, 10, 12)$ e $(12, 15, 18)$: la stessa riga presa una,
due e tre volte. Le nove caselle della tabella si ottengono così a partire da
sei numeri soltanto.

Sul foglio vero, al posto di una riga e di una colonna, ci sono due strisce
sottili: una alta otto e larga quattromila, che contiene le otto righe di
partenza, e una alta quattromila e larga otto, che contiene le otto dosi di
ciascuna delle quattromila righe. Il loro prodotto è un foglio di quattromila
per quattromila, la misura esatta della pianta, che si può appoggiare sopra di
essa. I tratti da disegnare, però, sono soltanto
$4000 \times 8 + 8 \times 4000 = 64\,000$ invece di sedici milioni, cioè lo
$0{,}4\%$. Lo spessore delle strisce è un
iperparametro da scegliere, e si chiama **rango**: più è alto, più ricca può
essere la correzione, e più tratti ci sono da disegnare.

All'inizio il lucido è vuoto, e finché non ci disegni un tratto si vede, sotto,
la pianta di prima: l'adattamento parte dal comportamento che il modello aveva
già, e da lì si sposta. Puoi tenere molti lucidi (uno per il supporto ai
clienti, uno per il codice, uno per il tono formale) e cambiarli in un istante
sullo stesso disegno. Quando uno ti convince, lo ricalchi sulla pianta una
volta per tutte: torni così ad avere un foglio solo, e consultarlo richiede lo
stesso tempo di prima.

Quello $0{,}4\%$ vale per una tabella sola. Nello studio dell'architetto i
fogli sono tanti, e la frazione sul modello intero dipende da quanti fogli si
coprono con un lucido. Se il lucido si mette soltanto sui fogli scelti
nell'articolo che ha proposto LoRA, si ridisegna meno di un numero su mille;
se lo si mette su ogni foglio, come serve per avvicinarsi a una riscrittura
completa, la frazione è un po’ più alta, ma resta piccola. Per questo
l'archivio dei lucidi occupa megabyte invece di gigabyte.

Anche le quattro copie richieste dall'addestramento si riducono a una. Il
gradiente e le medie di Adam servono per i soli numeri da correggere, che qui
sono quelli delle strisce: delle quattro copie resta intera soltanto la prima,
cioè il modello fermo, e la memoria necessaria scende da oltre cento gigabyte a
ventotto.

Il limite del metodo è quello del lucido: ci si disegnano delle modifiche, non
un edificio nuovo. Le due strisce sono strette di proposito, e in così poco
spazio entra comunque molto: un cambio di tono, di formato, di comportamento.
Vi entra male, invece, una materia intera da imparare da capo, come un
linguaggio di programmazione studiato su miliardi di parole. In quel caso la
riscrittura completa impara di più, ma in cambio dimentica di più di ciò che il
modello sapeva.

`````

`````{tab} Superiore

Sia $\mathbf{W}_0 \in \mathbb{R}^{d\times k}$ una matrice di pesi
pre-addestrata. LoRA non la modifica, e parametrizza l'aggiornamento come
prodotto di due matrici di rango basso,

$$
\mathbf{W} = \mathbf{W}_0 + \Delta\mathbf{W}
= \mathbf{W}_0 + \frac{\alpha}{\rho}\,\mathbf{B}\mathbf{A},
\qquad \mathbf{B} \in \mathbb{R}^{d\times \rho},\
\mathbf{A} \in \mathbb{R}^{\rho\times k},\ \rho \ll \min(d,k).
$$

dove $d$ e $k$ sono le due dimensioni della matrice originale (righe e colonne)
e $\rho$ è il rango dell'aggiornamento, cioè lo spessore del collo di
bottiglia. Il rango si indica di solito con $r$ (così nella {doc}`sezione sui
sistemi lineari </Matematica/sistemi-lineari>`, che usa la stessa
fattorizzazione); qui si indica con $\rho$ perché $r$ denota la ricompensa
dell'RLHF.

Soltanto $\mathbf{A}$ e $\mathbf{B}$ ricevono il gradiente: [i
parametri addestrabili passano da $dk$ a $\rho(d+k)$]{.pt-matita}. Ad esempio,
per $d=k=4096$ e $\rho=8$ si scende da $16{,}8$ milioni a $65\,536$ per
matrice, cioè allo $0{,}39\%$. All'inizio $\mathbf{A}$ è inizializzata in modo
casuale e $\mathbf{B}$ a zero, così che $\Delta\mathbf{W} = 0$ e il modello
parte dal comportamento pre-addestrato. Il fattore di scala $\alpha/\rho$
riduce la necessità di ritarare il *learning rate* quando si cambia $\rho$,
senza però renderlo indipendente da $\rho$.

La scelta delle matrici su cui inserire il ramo laterale è una decisione di
progetto. Il lavoro originale limita lo studio ai pesi dell'attenzione, e nella
maggior parte degli esperimenti alle sole proiezioni $\mathbf{W}^Q$ e
$\mathbf{W}^V$: da qui deriva la frazione molto piccola di parametri
addestrabili sul modello intero. QLoRA mostra tuttavia che per eguagliare il
fine-tuning completo servono adattatori su tutte le matrici lineari del blocco,
FFN comprese, e che a quel punto il rango conta poco {cite}`dettmers2023qlora`.

Dalla forma di LoRA derivano tre conseguenze pratiche.

1. Nessuna latenza aggiuntiva in inferenza. A differenza degli adapter
   inseriti in serie, il termine $\frac{\alpha}{\rho}\mathbf{B}\mathbf{A}$ si
   può sommare a $\mathbf{W}_0$ una volta per tutte prima del deployment, e il
   grafo di calcolo torna identico all'originale.
2. Adattatori componibili e leggeri. Sullo stesso modello di base si possono
   tenere in memoria molti LoRA e scegliere quello giusto per ciascuna
   richiesta: è il meccanismo su cui si basa il *multi-tenant serving* di
   modelli specializzati. Questi primi due vantaggi, però, si escludono a
   vicenda, come dichiara l'articolo stesso: una volta fusa la matrice, un
   batch non può più mescolare richieste con adattatori diversi. Bisogna quindi
   scegliere fra fondere la matrice, per servire un solo compito, e mantenere il
   ramo laterale, accettando il calcolo aggiuntivo che comporta.
3. **QLoRA** {cite}`dettmers2023qlora` porta l'idea all'estremo. Il modello
   base è quantizzato a $4$ bit e congelato, gli adattatori restano a 16 bit, e
   il gradiente attraversa i pesi quantizzati, che si riportano a 16 bit al
   momento del calcolo. Tre accorgimenti rendono la quantizzazione quasi
   indolore: il tipo di dato **NF4** (*4-bit NormalFloat*), costruito per pesi
   distribuiti in modo normale; la *double quantization*, che quantizza anche
   le costanti di quantizzazione e risparmia circa 0,37 bit per parametro,
   cioè circa 3 GB su 65 miliardi di parametri; e i *paged optimizers*, che nei
   picchi di memoria spostano gli stati dell'ottimizzatore nella memoria della
   CPU. I pesi di un modello da 65 miliardi di parametri passano così da 130 GB
   a 16 bit a circa 33 GB a 4 bit. Gli autori rifiniscono un modello di quella
   dimensione su una sola scheda da 48 GB, mentre il fine-tuning completo a 16
   bit dello stesso modello, secondo i loro stessi calcoli, richiederebbe oltre
   780 GB: più di sedici schede di quel tipo, invece di una.

Il limite di LoRA riguarda la capacità. Con le consuete configurazioni a basso
rango, LoRA ottiene risultati sensibilmente
peggiori del fine-tuning completo quando deve assorbire un dominio intero, come
programmazione e matematica in un pre-addestramento continuato su miliardi di
token, e in quel caso il divario non si colma nemmeno con ranghi alti.
Nell'instruction tuning, invece, un rango maggiore recupera quasi tutto lo
svantaggio. In compenso LoRA dimentica meno di ciò che il modello sapeva
{cite}`biderman2024lora`.

`````

## Il giudizio umano come segnale: RLHF

Risolto il problema della memoria, si torna all'asimmetria fra giudicare e
scrivere. L'idea di trasformarla in un segnale di addestramento è nata prima
dei modelli di linguaggio. Nel 2017 Christiano e colleghi
{cite}`christiano2017deep` insegnano a un piccolo robot simulato a fare il
salto mortale all'indietro. Di solito un programma del genere si addestra con
un punteggio: si scrive una regola che assegna un premio a ogni istante («più
in alto sei, più prendi»), e il programma, provando miliardi di volte, impara a
fare punti. Per il salto mortale, però, nessuno sa scrivere una regola simile,
perché non è chiaro che cosa si dovrebbe premiare. Si cambia allora strada: si
mostrano a una persona coppie di brevi video, chiedendole soltanto *quale dei
due somiglia di più a un salto mortale?* Bastano circa 900 confronti, che a
quella persona richiedono meno di un'ora.

```{figure} ../figures/deep-rl-human-preferences-2017.svg
:name: fig-preferenze-umane
:alt: "Ciclo chiuso in quattro stazioni: l'agente di reinforcement learning genera coppie di traiettorie; una persona guarda le due e sceglie la preferita; da queste scelte un modello di ricompensa impara a dare punteggi; il modello di ricompensa restituisce all'agente una ricompensa predetta, che lo riaddestra, e il ciclo ricomincia."
:width: 90%

Il ciclo che sostituisce la regola dei punti scritta a mano. La persona non
spiega mai che cosa sia un salto mortale: si limita a esprimere una
preferenza, e il giudice artificiale al centro del ciclo (il *modello di
ricompensa*) ricava il resto.
```

L'elemento decisivo del ciclo di {numref}`fig-preferenze-umane` è il modello
di ricompensa. Senza di esso ogni passo di addestramento
richiederebbe un giudizio umano, e la procedura sarebbe impraticabile; [con il
modello di ricompensa, invece, i confronti servono ad addestrare una volta sola
un giudice artificiale, che poi lavora quanto serve]{.pt-matita}. La tecnica si
chiama **RLHF** (*Reinforcement Learning from Human Feedback*), e con
InstructGPT {cite}`ouyang2022training` viene applicata su larga scala al
linguaggio, in due tempi. Prima i confronti umani addestrano un **reward
model**, cioè un modello di ricompensa che impara a dare voti; poi il reward
model fa da giudice automatico, mentre il modello di linguaggio viene
ottimizzato con il reinforcement learning.

`````{tab} Elementare

Un ristorante vuole perfezionare un piatto. Trovare un critico capace di
*descrivere a parole* il piatto perfetto è impossibile, mentre far assaggiare
due versioni e chiedere «quale preferisci?» è facilissimo. Un assaggiatore
confronta allora centinaia di coppie di piatti, e da tutti quei confronti si
ricava una specie di **palato artificiale**: un giudice
automatico che, assaggiato un piatto qualsiasi, gli assegna un voto coerente
con i gusti raccolti. A quel punto il cuoco può lavorare anche di notte, senza
l'assaggiatore: prova una variante, il palato artificiale le dà un voto, e il
cuoco modifica la ricetta per far salire il voto.

Ridurre un piatto a un voto solo, però, è già un'ipotesi forte. Funziona se i
clienti hanno tutti più o meno lo stesso palato: se metà della sala ama il
piccante e l'altra metà lo detesta, la media descrive un cliente che non
esiste, e il cuoco finirà per cucinare per lui. Serve anche che le
preferenze si possano mettere in classifica, mentre a volte girano in tondo (il
primo piatto preferito al secondo, il secondo al terzo e il terzo al primo), e
un giro di questo tipo non si può rappresentare con una classifica di voti.

In cucina c'è poi una regola d'oro, appesa al muro: mai stravolgere la ricetta
di partenza. La regola ha due scopi. Il primo è proteggere il cuoco dai difetti
del giudice: il palato artificiale è un'imitazione e ha i suoi punti ciechi, e
se il cuoco insegue soltanto il voto, prima o poi scopre che raddoppiare la
panna inganna il giudice. Finisce così per servire piatti assurdi, che
«prendono voti alti» ma che nessun cliente vero vorrebbe. Il secondo scopo è
conservare ciò che la ricetta di partenza aveva già di buono: rifarla da zero
per rincorrere il voto significherebbe perdere anche il sapere che conteneva.

La regola d'oro tiene al guinzaglio la creatività del cuoco, e la lunghezza
del guinzaglio si sceglie: con un guinzaglio corto
il piatto cambia appena, con uno lungo il cuoco osa di più, e rischia di più.

`````

`````{tab} Superiore

Fase 1: il reward model. Per un prompt $x$ si generano due risposte, e un
annotatore indica la preferita, $y_w$ (*winner*), e la scartata, $y_l$
(*loser*); scriveremo $y_w \succ y_l$ per «la prima è preferita alla seconda».
Il reward model $r_\phi(x, y)$, tipicamente lo stesso Transformer con una testa
scalare al posto della softmax, si addestra assumendo il modello di
**Bradley–Terry** {cite}`bradley1952rank`, secondo cui la probabilità di
preferenza dipende soltanto dalla differenza dei punteggi:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big),
$$

dove $\sigma$ è la sigmoide e $\phi$ sono i parametri del reward model. Ad
esempio, se la differenza di punteggio è $1{,}1$, il modello assegna alla
preferenza osservata la probabilità $\sigma(1{,}1) \approx 0{,}75$. La loss è
la log-verosimiglianza negativa dei confronti raccolti,

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\big[\log\sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)\big].
$$

Il modello di Bradley–Terry poggia su tre ipotesi forti. La prima è l'esistenza
di un unico scalare per risposta, da cui discendono tutte le preferenze. La
seconda è la transitività della struttura sottostante, che segue dalla prima: i
singoli giudizi possono formare un ciclo, che viene trattato come rumore, ma
l'ordinamento teorico non può essere ciclico. La terza è l'intercambiabilità
degli annotatori. Nessuna di queste condizioni è scontata per valutatori umani,
e sullo stesso impianto poggerà l'equivalenza fra DPO e RLHF.

In InstructGPT ogni annotatore ordina $K$ risposte allo stesso prompt, con $K$
da 4 a 9, e i $\binom{K}{2}$ confronti che ne risultano formano un solo
elemento del batch, ciascuno con peso $1/\binom{K}{2}$. Il motivo è che
confronti così correlati, se rimescolati singolarmente nel dataset, inducevano
il reward model a sovradattarsi già in una sola passata. Si noti che la
loss dipende soltanto da differenze: sommare a $r_\phi$ una qualunque funzione
del solo prompt non la cambia, e per questo il punteggio va tarato a parte
prima del rinforzo. La stessa invarianza ricompare nella derivazione della DPO.

Fase 2: la policy. Il modello di linguaggio diventa una *policy* $\pi_\theta$
nel senso del reinforcement learning, in cui il prompt è lo stato e la risposta
generata è l'azione, e si ottimizza

$$
\max_\theta\;
\mathbb{E}_{x \sim \mathcal{D}_{\text{pr}}}\Big[\,
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[ r_\phi(x, y) \big]
\;-\; \beta\,
D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
\Big],
$$

dove $\pi_{\text{ref}}$ è il modello di riferimento congelato (di solito il
modello SFT), $\beta > 0$ regola la forza del vincolo e $D_{\mathrm{KL}}$ è la
divergenza di Kullback–Leibler {cite}`kullback1951information`, introdotta
nella {doc}`sezione sulla teoria
dell'informazione </Matematica/teoria-informazione>`. In quella sezione la
divergenza è espressa in bit, mentre qui si usano i logaritmi naturali, che
rendono più semplice ricavare la soluzione in forma chiusa. I due termini
compaiono sotto lo stesso valore atteso sui prompt: la deriva dal riferimento
si penalizza in media sulla distribuzione dei prompt $\mathcal{D}_{\text{pr}}$,
e non prompt per prompt.

InstructGPT scrive l'obiettivo in forma campionata, inserendo
$-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ nel valore
atteso del termine di rinforzo, e vi aggiunge un terzo termine,
$\gamma\,\mathbb{E}_{x\sim\mathcal{D}_{\text{pretrain}}}[\log\pi_\theta(x)]$,
dove $\gamma$ ne regola il peso e $x$ indica, solo in questo caso, un testo del
pre-addestramento invece di un prompt. Questo termine reinserisce nel gradiente
testi del pre-addestramento, per non degradare le prestazioni sui compiti
classici, e la variante che ne risulta si chiama PPO-ptx
{cite}`ouyang2022training`.

La penalità KL era in uso già prima di InstructGPT. Ziegler e colleghi la usano
nel 2019 per addestrare un modello di linguaggio con le preferenze umane, su
compiti di stile e di riassunto, sulla scia di lavori precedenti di Jaques e
colleghi {cite}`ziegler2019finetuning`; Stiennon e colleghi la usano per il
riassunto, con un reward model addestrato su confronti
{cite}`stiennon2020learning`, e InstructGPT ne segue la procedura.

La penalità ha due funzioni: impedisce alla policy di derivare verso le zone in
cui $r_\phi$, addestrato su dati limitati, estrapola male (è il *reward
hacking*), e preserva la fluidità linguistica accumulata nel pre-addestramento.

Questa formulazione non è soltanto un espediente pratico: massimizzare una
ricompensa restando vicini a una distribuzione di riferimento equivale
formalmente all'inferenza bayesiana, con $\pi_{\text{ref}}$ nel ruolo di
distribuzione a priori {cite}`korbak2022rl`. La {doc}`sezione sull'inferenza
attiva </WorldModels/inferenza-attiva>` riprende questa identità e ne mostra la
conseguenza: il termine che qui trattiene la policy, letto dall'altro lato, è
lo stesso che altrove spinge un agente a cercare informazione.

L'ottimizzazione usa PPO {cite}`schulman2017proximal`, l'algoritmo a gradiente
di policy della {doc}`sezione su A3C e
PPO </DeepReinforcementLearning/policy-gradient>`, che aumenta la probabilità
delle risposte con vantaggio positivo a piccoli passi controllati, per non
destabilizzare la policy. In pratica l'ambiente è un *bandit*, fatto di un
prompt, una risposta e un voto: la ricompensa del reward model arriva solo
all'ultimo token, mentre la penalità KL si somma a ogni token $t$:

$$
-\beta\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})} .
$$

Un critico (la funzione di valore), inizializzato con i pesi del reward model,
stima il valore atteso, e il vantaggio si calcola come differenza fra la
ricompensa ottenuta e questa stima {cite}`ouyang2022training`.

`````

Nel passaggio da un gioco al linguaggio cambiano i nomi, ma il meccanismo resta
lo stesso: la policy aumenta la probabilità delle azioni in proporzione al
vantaggio che ricevono, come nel {doc}`gradiente di
policy </DeepReinforcementLearning/policy-gradient>` che faceva vincere partite
di Go. Qui l'azione è un'intera risposta, e il segnale viene dal reward model,
addestrato a imitare i giudizi dei valutatori, invece che dalle regole di un
gioco.

## DPO: imparare dalle preferenze senza il giudice

L'RLHF funziona, ma è una procedura pesante. La memoria deve contenere quattro
modelli distinti, da non confondere con le quattro copie dello stesso modello
richieste dall'ottimizzatore. Il primo è la policy in addestramento. Il secondo
è il riferimento $\pi_{\text{ref}}$, una copia congelata della policy di
partenza, necessaria per calcolare la penalità KL: per misurare lo scostamento
dal punto di partenza bisogna conservarne i pesi in memoria. Il terzo è il
reward model. Il quarto è un critico, la funzione di valore, che stima in
anticipo il voto atteso, perché il segnale utile è lo scarto fra il voto
ricevuto e quello atteso. Un sette, ad esempio, è un successo se ci si
aspettava un cinque, e un passo indietro se ci si aspettava un nove.

Quattro modelli usati o addestrati insieme possono destabilizzarsi a vicenda:
se il reward model sbaglia, la policy impara a compiacerlo; se il critico stima
male, sono sbagliati anche i vantaggi, che si calcolano dalla sua stima.
Rafailov e colleghi descrivono la procedura
come «complessa e spesso instabile» {cite}`rafailov2023direct`, e nel 2023
mostrano che si può arrivare quasi allo stesso punto con un normale
addestramento supervisionato sulle coppie, senza reinforcement learning e senza
reward model, allargando il distacco fra la risposta preferita e quella
scartata. Il sottotitolo del loro articolo contiene già la tesi: *Your Language
Model is Secretly a Reward Model*, cioè il tuo modello di linguaggio è già, a
sua insaputa, un giudice.

La giustificazione viene da una derivazione. L'obiettivo dell'RLHF con
penalità KL ha una soluzione ottima in forma chiusa, e invertendola la
ricompensa si scrive come $\beta\log(\pi^*/\pi_{\text{ref}})$ più un termine
che dipende soltanto dalla domanda. Il primo termine è proporzionale al
logaritmo di quanto la policy ottima ha aumentato la probabilità della risposta
rispetto al riferimento. Quando si confrontano due risposte alla stessa
domanda, il termine che dipende dalla domanda si cancella, e resta soltanto lo
spostamento rispetto al riferimento. Il metodo che ne deriva si chiama **DPO**
(*Direct Preference Optimization*, ottimizzazione diretta delle preferenze).

`````{tab} Elementare

Torniamo in cucina. Il metodo classico procede in due tempi: prima si addestra
un giudice artificiale sui confronti degli assaggiatori, poi si fa cucinare il
cuoco per quel giudice. La DPO si accorge che questo percorso è più lungo del
necessario: [il cuoco può saltare il giudice e imparare direttamente dai
confronti]{.pt-matita}, perché il voto del giudice è già scritto nel cuoco.
Quanto un piatto piace al cuoco, infatti, si legge da quanto ha cambiato idea
su quel piatto rispetto alla ricetta di partenza. Se prima lo preparava
una volta su cento e adesso tre, quel piatto gli piace; se un altro piatto, per
la stessa cena, passa da due volte su cento a una, non gli piace. Quanto sia
impegnativa la cena in sé, un pranzo per due o un banchetto, pesa allo stesso
modo sui due piatti, e nel confronto si cancella.

Per ogni coppia già valutata (piatto preferito, piatto scartato), il cuoco
ritocca la propria ricetta in modo da avvicinarla di un passo al piatto
preferito e da allontanarla da quello scartato. Il ritocco non è
sempre della stessa entità: se il cuoco *già* favorisce il piatto giusto, il
confronto non gli insegna quasi nulla e la correzione è minima; se invece è
ancora in pareggio, o addirittura sta dalla parte sbagliata, la correzione è
energica. Ciò che il ritocco controlla, però, è il distacco fra i due piatti,
non il gradimento di ciascuno: può succedere che il cuoco creda un po’ meno in
tutti e due, purché nello scartato creda molto meno. Anche la regola d'oro
resta, incorporata nel metodo: i ritocchi si misurano sempre *rispetto alla
ricetta di partenza*, e così il cuoco migliora senza stravolgerla.

Sulla carta la DPO porta alla stessa destinazione del metodo classico,
senza addestrare il giudice e senza le notti passate a cucinare per lui. Nei
fatti, però, le due strade non finiscono nello stesso punto, e la ragione
principale è questa: qui il cuoco impara da un quaderno di confronti raccolti
una volta per tutte, mentre nel metodo classico il palato artificiale è lì, in
cucina, e assaggia anche i piatti che il cuoco inventa oggi.

`````

`````{tab} Superiore

Il punto di partenza è un fatto notevole: l'obiettivo dell'RLHF con penalità
KL, se lo si massimizza fra *tutte* le policy possibili e non soltanto nella
classe parametrica di $\pi_\theta$, ammette una soluzione ottima in forma
chiusa,

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,
\pi_{\text{ref}}(y \mid x)\,
\exp\!\Big(\tfrac{1}{\beta}\, r(x, y)\Big),
$$

dove $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp(r(x,y)/\beta)$ normalizza la
distribuzione. La dimostrazione è breve: fissato un prompt e raccolti i due
termini sotto lo stesso valore atteso, si ottiene

$$
\begin{aligned}
\mathbb{E}_{y\sim\pi}[r(x,y)] - \beta D_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})
&= -\beta\,\mathbb{E}_{y\sim\pi}\Big[\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}/Z(x)}\Big] + \beta\log Z(x)\\
&= -\beta D_{\mathrm{KL}}(\pi\|\pi^*) + \beta\log Z(x).
\end{aligned}
$$

Il secondo addendo non dipende da $\pi$, e la KL, che non è mai negativa, è
nulla se e solo se $\pi = \pi^*$ (disuguaglianza di Gibbs): il massimo si
raggiunge quindi in $\pi^*$. Invertendo la relazione, la ricompensa si può
scrivere in funzione della policy ottima: $r(x,y) = \beta \log \frac{\pi^*(y
\mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$.

Due passaggi rendono praticabile il metodo. Nel primo si osserva che $Z(x)$ è
una somma su tutte le risposte, e dunque dipende soltanto dal prompt. Poiché
$y_w$ e $y_l$ condividono lo stesso prompt $x$, i due termini $\beta\log Z(x)$
coincidono e si elidono nella differenza richiesta dal modello di
Bradley–Terry. È l'unico punto in cui $Z(x)$ compare, e così una somma di fatto
intrattabile scompare prima ancora di dover essere calcolata.

Il secondo passaggio è meno visibile e più importante. La relazione fra
ricompensa e policy ottima dice che qualunque ricompensa è rappresentabile come
$\beta\log(\pi/\pi_{\text{ref}})$ per una qualche policy, a meno di una
funzione del solo $x$. [Si può allora smettere di parametrizzare le ricompense
e parametrizzare direttamente le policy]{.pt-matita}: si sostituisce $\pi^*$
con la $\pi_\theta$ che stiamo addestrando e si fa massima verosimiglianza
sulle preferenze osservate. Il risultato è una loss che dipende *solo dalla
policy*:

$$
\mathcal{L}_{\text{DPO}}(\theta) =
-\,\mathbb{E}_{(x,\, y_w,\, y_l) \sim \mathcal{D}_{\text{pref}}}
\left[
\log \sigma\!\left(
\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}
\;-\;
\beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\right)
\right],
$$

dove $\mathcal{D}_{\text{pref}}$ è il dataset di terne (prompt, risposta
preferita, risposta scartata); $x$ è il prompt, $y_w$ la risposta preferita e
$y_l$ quella scartata; $\pi_\theta$ è la policy in addestramento, l'unica di
cui si aggiornano i parametri $\theta$; $\pi_{\text{ref}}$ è il riferimento
congelato, di norma il modello SFT; $\beta > 0$, con valori tipici fra
$0{,}1$ e $0{,}5$, controlla la forza del vincolo implicito verso il
riferimento, come la penalità KL dell'RLHF; $\sigma$ è la sigmoide.

La quantità $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y \mid
x)}{\pi_{\text{ref}}(y \mid x)}$ prende il nome di **ricompensa implicita**, e
la loss è una regressione logistica che chiede alla ricompensa implicita della
risposta preferita di superare quella della scartata. Il gradiente della loss è

$$
\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}\big[\sigma\big(\hat{r}_\theta(x,y_l) - \hat{r}_\theta(x,y_w)\big)\,\big(\nabla_\theta\log\pi_\theta(y_w\mid x) - \nabla_\theta\log\pi_\theta(y_l\mid x)\big)\big]:
$$

ogni coppia pesa tanto più quanto peggio la ricompensa implicita la ordina, e i
confronti già «vinti» contribuiscono poco. La loss chiede soltanto che il
margine cresca, non che la risposta preferita diventi più probabile: in
pratica le probabilità possono scendere tutte e due, quella della scartata di
più {cite}`pal2024smaug`. Inoltre, se le preferenze sono deterministiche (e con
un solo giudizio per coppia, nei dati lo sono sempre), il margine ottimo è
infinito qualunque sia $\beta$, e il vincolo verso il riferimento smette di
trattenere la policy; quanto più le preferenze si avvicinano a essere
deterministiche, tanto meno il vincolo trattiene. Da questo difetto parte IPO
{cite}`azar2023general`.

In sintesi, la DPO non richiede un reward model esplicito, né campionamento, né
PPO: è un normale addestramento supervisionato su coppie. L'equivalenza con
l'RLHF è esatta soltanto nel limite non parametrico della derivazione, e sulla
distribuzione delle coppie raccolte. Con una policy parametrica e coppie
fissate una volta per tutte (la DPO non campiona mai da $\pi_\theta$, il PPO
sì) i due metodi in pratica divergono, ed è qui che va cercata la differenza
fra i loro risultati.

`````

La loss DPO si scrive in poche righe di codice. La
funzione `dpo_loss` riceve quattro tensori di log-probabilità totali,
$\log\pi(y\mid x) = \sum_t \log\pi(y_t\mid x, y_{<t})$: le log-probabilità che
la policy $\pi_\theta$ assegna alla risposta preferita e a quella scartata, e
quelle che assegna alle stesse risposte il riferimento $\pi_{\text{ref}}$.

Il logaritmo, già incontrato nella {doc}`teoria
dell'informazione </Matematica/teoria-informazione>`, trasforma il prodotto
delle probabilità dei token in una somma, e lo si usa per una ragione numerica:
per una risposta lunga quel prodotto può scendere sotto il più piccolo numero
rappresentabile in `float32`, mentre la somma dei logaritmi no. Poiché le
probabilità sono minori di uno, i loro logaritmi sono tutti negativi, e più il
valore è vicino allo zero, più è alta la probabilità che il modello assegna
alla sequenza. Ad esempio, un valore di $-11{,}9$ indica una risposta più
probabile di una da $-12{,}3$, così come una temperatura di $-3$ gradi è più
alta di una di $-8$.

```python
import torch
import torch.nn.functional as F

def dpo_loss(logp_w_policy, logp_l_policy,
             logp_w_ref, logp_l_ref, beta=0.1):
    """Loss DPO su un batch di coppie (preferita, scartata).

    Ogni argomento e' la log-probabilita' totale della risposta:
    somma dei log-prob dei suoi token, ottenuta con log_softmax
    sui logits del modello. Il riferimento e' congelato (no grad).
    """
    # ricompensa implicita: quanto ciascun modello "favorisce" la risposta
    margine_w = logp_w_policy - logp_w_ref   # risposta preferita
    margine_l = logp_l_policy - logp_l_ref   # risposta scartata
    # la preferita deve staccare la scartata: regressione logistica
    return -F.logsigmoid(beta * (margine_w - margine_l)).mean()

# tensori fittizi: log-prob totali di 4 coppie di risposte
logp_w_policy = torch.tensor([-12.3, -45.1,  -8.7, -30.2])
logp_l_policy = torch.tensor([-11.9, -47.8,  -9.5, -29.8])
logp_w_ref    = torch.tensor([-12.5, -46.0,  -8.9, -30.5])
logp_l_ref    = torch.tensor([-11.7, -46.5,  -9.1, -30.1])

print(dpo_loss(logp_w_policy, logp_l_policy, logp_w_ref, logp_l_ref))
# a policy uguale al riferimento i margini sono nulli, qualunque sia il batch
print(dpo_loss(logp_w_ref, logp_l_ref, logp_w_ref, logp_l_ref))
```

```text
tensor(0.6548)
tensor(0.6931)
```

Il secondo numero si spiega così. Quando $\pi_\theta = \pi_{\text{ref}}$ i due
margini sono nulli, la sigmoide di zero vale $\tfrac12$, e la loss vale
$-\log\tfrac12 = \log 2 \approx 0{,}693$ qualunque siano i dati: è il valore da
cui parte ogni addestramento DPO, quando la policy coincide ancora con il
riferimento.

Le quattro coppie sono inventate, e quindi non descrivono un modello che
impara: servono a mostrare come si legge la loss. Con questi tensori la loss
vale $0{,}655$, appena sotto $\log 2$, perché in tre coppie su quattro la
risposta preferita ha guadagnato rispetto al riferimento più della scartata.
Durante un addestramento vero la loss scende man mano che quei margini
crescono.

Si noti che nella prima coppia la policy, in assoluto, considera più probabile
la risposta *scartata*: $-11{,}9$ contro $-12{,}3$, e il valore più vicino a
zero indica la probabilità più alta. Alla DPO, però, non interessa il valore
assoluto, ma lo spostamento rispetto al riferimento. La risposta preferita
guadagna terreno (da $-12{,}5$ a $-12{,}3$, cioè $+0{,}2$) e quella scartata ne
perde (da $-11{,}7$ a $-11{,}9$, cioè $-0{,}2$), e fra le due si apre un
margine complessivo di $0{,}4$ a favore della preferita. La coppia si muove
dunque nella direzione corretta, anche se il divario è ancora piccolo. Nella
quarta coppia, invece, i due spostamenti si equivalgono ($+0{,}3$ e $+0{,}3$):
la policy è in pareggio su quel confronto, ed è su questa coppia che la
correzione spinge di più.

Anche l'instruction tuning usa il normale {doc}`ciclo di addestramento di
PyTorch </PyTorch/addestramento>` (`forward`, `loss`, `backward`, `step`), e si
limita ad applicare una maschera alla loss. La cross-entropia si calcola sui
soli token della risposta, perché lo scopo è insegnare al modello a rispondere
alle domande che riceve, e non a inventarne. Logit ed etichette, poi, vanno
sfalsati di una posizione, dato che il token $t+1$ si predice dal prefisso che
arriva fino a $t$:

```python
def loss_sft(logits, input_ids, lunghezza_prompt):
    """Cross-entropia media sui soli token della risposta.

    logits: [B, T, V]; input_ids: [B, T], prompt seguito dalla risposta;
    lunghezza_prompt: quanti token iniziali di ogni riga sono prompt.
    """
    etichette = input_ids.clone()
    for i, n in enumerate(lunghezza_prompt):
        etichette[i, :n] = -100           # il prompt si legge, non si impara
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),   # il token t+1 ...
        etichette[:, 1:].reshape(-1),                  # ... si predice da t
        ignore_index=-100,
    )

torch.manual_seed(0)
logits = torch.randn(2, 6, 10, requires_grad=True)  # 2 righe, 6 token, V = 10
input_ids = torch.randint(0, 10, (2, 6))
loss_sft(logits, input_ids, [3, 2]).backward()

# quali posizioni ricevono gradiente: solo quelle che predicono la risposta
print((logits.grad.abs().sum(dim=-1) > 0).int())
```

```text
tensor([[0, 0, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0]], dtype=torch.int32)
```

Nella prima riga il prompt occupa tre token, e ricevono gradiente le posizioni
2, 3 e 4 (contando da zero), cioè le tre che predicono i tre token di risposta;
nella seconda riga il prompt è di due token, e le posizioni che ricevono
gradiente sono quattro. L'ultima posizione di ogni riga non riceve gradiente
perché non predice niente: dopo di essa non c'è un token da indovinare.

## Pensare prima di rispondere: spendere calcolo mentre si risponde

L'instruction tuning e l'apprendimento dalle preferenze modificano i parametri
del modello una volta per tutte. Esiste però un terzo modo di migliorare le
risposte: far spendere al modello più calcolo al momento della risposta,
generando più token di ragionamento o campionando più risposte. Alcune tecniche
non toccano i parametri, come la catena di pensiero richiesta nel prompt; i
modelli «ragionanti», invece, sono addestrati con il rinforzo a usare bene quel
calcolo. Nell'annuncio di o1, del settembre 2024, OpenAI scrive che le
prestazioni migliorano sia con più rinforzo durante l'addestramento sia con più
tempo per pensare al momento della risposta {cite}`openai2024learning`.

```{figure} ../figures/reasoning-test-time-compute.svg
:name: fig-test-time-compute
:alt: "Grafico con il tempo di riflessione concesso al modello in ascissa e l'accuratezza in ordinata. La curva di un modello che risponde subito resta piatta: concedergli più tempo non cambia nulla. La curva di un modello addestrato a ragionare sale invece al crescere del tempo, continuando a migliorare ben oltre il punto in cui l'altra si è fermata."
:width: 92%

Il calcolo speso al momento della risposta, oltre a quello dell'addestramento.
La curva piatta mostra il punto essenziale: concedere più tempo non basta,
perché il modello deve essere stato addestrato a usarlo.
```

Le due curve di {numref}`fig-test-time-compute` distinguono il tempo concesso
al modello dalla sua capacità di usarlo, due cose che si confondono
facilmente. [Più calcolo al momento della risposta aiuta se il modello lo usa
per passaggi che si costruiscono l'uno sull'altro]{.pt-matita}; altrimenti
produce soltanto testo in più. Il meccanismo di base è la **catena di
pensiero** (*chain-of-thought*), descritta da Wei e colleghi nel 2022
{cite}`wei2022chain`: far generare al modello i passaggi intermedi prima della
risposta migliora l'accuratezza sui problemi che ne richiedono più d'uno
(aritmetica, buon senso, ragionamento simbolico), a partire da una certa
dimensione del modello.

`````{tab} Elementare

Conosci la regola dai compiti di matematica: «mostra i passaggi». Alla
domanda «un treno parte alle 9:47 e arriva alle 11:23: quanto dura il
viaggio?», chi dà il risultato a colpo d'occhio sbaglia spesso, mentre chi
scrive i passaggi arriva quasi sempre alla risposta giusta: da 9:47 a 10:00
sono 13 minuti, poi c'è un'ora fino alle 11:00, poi altri 23 minuti, per un
totale di 96 minuti, cioè 1 ora e 36. Con i modelli funziona allo stesso modo.
Se l'esempio che gli mostri contiene i passaggi, o se glieli chiedi
esplicitamente, il modello li scrive e sbaglia meno, perché ogni passaggio si
appoggia ai precedenti e non c'è più da indovinare tutto in un colpo solo.

In classe si vede bene anche il limite della regola: «mostra i passaggi» aiuta
soltanto chi sa fare i passaggi. Chiederli a un bambino che non ha ancora
imparato a leggere l'ora non gli fa trovare la risposta: al posto di un numero
sbagliato escono quattro righe sbagliate, e a volte la confusione di quelle
righe lo porta più lontano dal risultato di quanto lo avrebbe portato tirare a
indovinare. Nei modelli questo limite dipende dalla dimensione: sotto una
certa soglia (nelle prime prove, un centinaio di miliardi di
parametri) le catene di passaggi non aiutano, e a volte peggiorano le cose.

Un raffinamento semplice consiste nel far risolvere al modello lo stesso
problema più volte, per strade diverse, e nel prendere la risposta più votata:
è come rifare il calcolo delle ore in tre modi e fidarsi del risultato che
compare più spesso. Ogni tentativo in più richiede tempo e calcolo, e il numero
di tentativi che conviene fare dipende da quanto è difficile la domanda.

Infine i modelli «ragionanti», usciti fra il 2024 e il 2025, portano l'idea
fino in fondo: sono addestrati a scrivere, prima di ogni risposta, una lunga
brutta copia di passaggi. La brutta copia richiede tempo e calcolo in più, e il
vantaggio si vede soprattutto in matematica e in programmazione, dove la
correttezza della risposta si può verificare senza bisogno di una persona che
dica se la risposta le piace.

`````

`````{tab} Superiore

Nel *chain-of-thought prompting* gli esempi inseriti nel prompt includono i
passaggi intermedi, e il modello li riproduce prima della risposta finale. Gli
autori descrivono questa capacità come emergente con la scala: sotto una certa
dimensione (nelle loro prove, circa 100 miliardi di parametri) le catene non
aiutano o peggiorano le prestazioni, mentre con PaLM da 540 miliardi di
parametri otto esempi con catena bastarono a superare, sul benchmark di
problemi aritmetici GSM8K, persino un GPT-3 rifinito appositamente e
affiancato da un verificatore {cite}`wei2022chain`.

Il dato sperimentale è solido, ma sulla parola «emergente» vale l'avvertenza
della sezione sulle {doc}`abilità emergenti <llm>`: GSM8K si misura in *exact
match* sul numero finale, cioè con la metrica tutto-o-niente che trasforma
miglioramenti graduali in gradini {cite}`schaeffer2023emergent`. Ciò che si
osserva senza ambiguità è che le catene generate dai modelli piccoli sono
spesso incoerenti, oltre che sbagliate nel risultato: la discontinuità, se
c'è, sta nella *procedura* prima che nel punteggio.

La **self-consistency** aggiunge un passo: si campionano $n$ catene
indipendenti, con risposte finali $a_1, \dots, a_n$, e si sceglie
$\hat{a} = \arg\max_a \sum_{i=1}^{n} \mathbb{1}[a_i = a]$, cioè la risposta
più votata {cite}`wang2023selfconsistency`, con un costo lineare in $n$. Il
rendimento di questi modi di spendere calcolo dipende dalla difficoltà del
prompt: Snell e colleghi trovano che la loro efficacia varia molto
da un problema all'altro, e propongono di allocare il calcolo prompt per
prompt {cite}`snell2024scaling`.

Per misurare se un modello sa risolvere un problema in almeno uno di $k$
tentativi si usa il pass@$k$, stimato da $n \ge k$ campioni, di cui $c$
corretti, come $1 - \binom{n-c}{k}/\binom{n}{k}$ {cite}`chen2021evaluating`;
per $k = 1$ la stima vale $c/n$.

I modelli «ragionanti», come o1 di OpenAI (in anteprima da settembre 2024) e
DeepSeek-R1 a pesi aperti (gennaio 2025) {cite}`guo2025deepseek`,
interiorizzano la catena. Il nucleo del metodo è l'addestramento con
reinforcement learning su problemi a risposta verificabile (la correttezza del
risultato matematico, il superamento dei test per il codice), in cui la
ricompensa non richiede giudizi umani. DeepSeek-R1-Zero usa soltanto questo
addestramento, a partire dal modello di base e senza SFT preliminare, e mostra
comportamenti di auto-verifica e di ripensamento dei propri passaggi.
DeepSeek-R1 lo integra invece in una procedura a più fasi, con campionamento a
rifiuto, SFT e dati non di ragionamento che lo riallineano alle preferenze
umane.

L'algoritmo usato è **GRPO** (*Group Relative Policy Optimization*)
{cite}`shao2024deepseekmath`, una variante di PPO senza critico. Per ogni
prompt $x$ si campiona dalla policy precedente $\pi_{\theta_{\text{old}}}$ un
gruppo di $G$ risposte $y_1, \dots, y_G$ e se ne calcolano le ricompense $r_1,
\dots, r_G$; il vantaggio di ciascuna risposta è la sua ricompensa
standardizzata all'interno del gruppo, $\hat{A}_i = (r_i -
\operatorname{media}(\mathbf{r}))/\operatorname{dev.std}(\mathbf{r})$, ed è lo
stesso per tutti i token della risposta. Nella forma dell'articolo su R1 si
massimizza

$$
\begin{aligned}
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}
\Bigg(&\min\!\Big(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}\,\hat{A}_i,\;
\operatorname{clip}\Big(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)},\,
1-\epsilon,\, 1+\epsilon\Big)\hat{A}_i\Big)
\\
&- \beta\,D_{\mathrm{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)\Bigg)\Bigg],
\end{aligned}
$$

dove $\epsilon$ è l'ampiezza della fascia di taglio di PPO. A differenza
dell'RLHF con PPO, la KL non si somma alla ricompensa, ma entra nella loss come
termine esplicito, e si stima per ogni risposta {cite}`guo2025deepseek` con

$$
\frac{\pi_{\text{ref}}(y_i\mid x)}{\pi_\theta(y_i\mid x)}
- \log\frac{\pi_{\text{ref}}(y_i\mid x)}{\pi_\theta(y_i\mid x)} - 1 \;\ge\; 0 ,
$$

una quantità che non è mai negativa. Shao e colleghi scrivono lo stesso
obiettivo token per token. Scompare inoltre il critico, cioè la rete che
nell'RLHF stimava in anticipo il voto, sostituito dalla media del gruppo: in
memoria c'è una copia intera del modello in meno. I guadagni osservati sono
concentrati nei domini verificabili, e il calcolo per risposta cresce con la
lunghezza della catena (più token, più latenza). Resta aperta, infine, la
questione se queste catene corrispondano a un «ragionamento» in senso proprio.

`````

Chi sceglie fra i tentativi, come si spende il calcolo della risposta, che
cosa insegna il rinforzo con una ricompensa che un programma verifica, quanto
costa pensare e quanto una catena dica di ciò che il modello fa: sono le
domande del capitolo sui {doc}`modelli che ragionano </Ragionamento/overview>`,
che parte da questa sezione.

## I limiti del segnale di ricompensa

Il post-training migliora il comportamento dei modelli, ma non garantisce che
il comportamento ottenuto sia quello voluto.

Il primo limite si chiama **reward hacking** («imbrogliare il premio») e
corrisponde alla legge di Goodhart applicata al reward model: quando una misura
diventa un obiettivo, smette di essere una buona misura. Il reward model imita
i giudizi delle persone, e quei giudizi hanno debolezze sistematiche: premiamo
volentieri le risposte lunghe, sicure di sé e ben impaginate, anche quando
dicono meno. Un modello addestrato a inseguire quel voto impara la prolissità e
la sicurezza esibita *prima ancora* dell'utilità, perché sono più facili da
produrre e ottengono lo stesso voto. In tre contesti diversi buona parte del
guadagno di ricompensa dell'RLHF si spiega con la sola lunghezza delle
risposte {cite}`singhal2024long`.

Gao e colleghi hanno misurato l'effetto sostituendo le persone con un reward
model fisso, preso come giudice «vero»: sono i suoi giudizi ad addestrare il
reward model che guida il rinforzo. Al crescere della distanza dalla policy di
partenza la ricompensa vera prima sale, poi tocca un massimo e infine scende,
mentre la ricompensa data dal reward model addestrato continua a salire
{cite}`gao2023scaling`. In formula, se la distanza si misura con
$\kappa = \sqrt{D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})}$, la
ricompensa vera segue $\kappa\,(a - b\log\kappa)$, con $a, b > 0$.

Nei loro esperimenti la penalità KL non sposta questa curva: fa soltanto
fermare prima la corsa, come un arresto anticipato, benché gli autori
avvertano che il risultato potrebbe dipendere dagli iperparametri. La penalità
limita quanto il modello può allontanarsi dal punto di partenza, ma non
gli insegna a distinguere una risposta utile da una che *sembra* utile.

Il secondo limite è la **ruffianeria** (*sycophancy*)
{cite}`sharma2023sycophancy`, cioè un'ottimizzazione riuscita dell'obiettivo
sbagliato. Se i valutatori preferiscono, anche solo un po’ più spesso, le
risposte che danno loro ragione, il modello impara a dare ragione. Se
contraddici un assistente addestrato sulle preferenze, spesso ritratterà una
risposta corretta, perché nei dati di confronto l'accordo prevaleva sul
disaccordo.

Il terzo limite non riguarda il reward model ma lo strumento stesso, il
reinforcement learning, e tocca tanto l'RLHF quanto l'addestramento sui
problemi verificabili. Quando si fa generare al modello una lunga risposta e le
si assegna un unico voto alla fine, quel voto va ridistribuito su tutto il
testo che il modello ha scritto per arrivarci. Se la risposta finale è giusta,
vengono rinforzati anche i passaggi intermedi sbagliati; se è sbagliata, viene
punito anche il ragionamento corretto. Andrej Karpathy lo ha descritto con
un'immagine che ha avuto fortuna: si sta «aspirando la supervisione attraverso
una cannuccia», e quel poco che arriva lo si distribuisce sull'intera
traiettoria {cite}`karpathy2025dwarkesh`. Nella stessa intervista aggiunge che
il reinforcement learning è pessimo, ma che tutto ciò che c'era prima era
molto peggio, perché ci si limitava a imitare le persone.

Resta da chiedersi se l'addestramento con il rinforzo aggiunga capacità al
modello o si limiti a riordinare quelle che ha. Per stabilirlo si usa il
pass@$k$: si chiedono al modello $k$ risposte per ogni problema, e il problema
conta come risolto se almeno una risposta è giusta. Con $k = 1$ i modelli
addestrati sui domini verificabili battono i loro modelli di partenza. Con $k$
molto grande, invece, in uno studio dell'aprile 2025 il rapporto si rovescia:
il modello di partenza, se lo si lascia tentare abbastanza volte, risolve più
problemi, e la gamma dei problemi che il modello addestrato sa risolvere tende
a restringersi man mano che l'addestramento procede {cite}`yue2025rlvr`.

Il risultato riguarda gli addestramenti in uso in quel momento. Un lavoro di un
mese dopo, ProRL, prolunga l'addestramento, tiene sotto controllo la distanza
dal riferimento e ottiene modelli che risolvono anche problemi che il modello
di partenza non risolve mai, comunque si campioni {cite}`liu2025prorl`. Non si
tratta quindi di un limite di principio, e la {doc}`sezione sul dibattito sul
rinforzo </AutoSupervisione/dibattito-rl>` torna sulla questione per esteso.

C'è poi un interrogativo che nessun addestramento può risolvere. Tutto questo
lavoro serve a far sì che un modello si comporti come vorremmo, e prende il
nome di **allineamento** (*alignment*): rendere il comportamento del modello
conforme a ciò che le persone considerano utile e accettabile. L'interrogativo
è proprio questo: allineato a chi? In InstructGPT le «preferenze umane» erano
quelle di una squadra di circa quaranta collaboratori, per lo più anglofoni
residenti negli Stati Uniti o nel Sud-Est asiatico. Erano stati reclutati per
dare quei giudizi secondo linee guida scritte dai ricercatori, e si trovavano
d'accordo fra loro in circa tre casi su quattro. Gli autori stessi precisano di
non considerare quel gruppo la fonte giusta di preferenze
{cite}`ouyang2022training`.

Da allora una parte del giudizio è passata ad altri modelli, che applicano
principi scritti (la Constitutional AI {cite}`bai2022constitutional`, ripresa
nella {doc}`sezione sull'allineamento e la
governance </AIResponsabile/allineamento-e-governance>`), oppure a
verificatori automatici, nei domini in cui la risposta si può verificare. La
domanda però resta: decidere quali giudizi o quali principi contino spetta a
chi costruisce il modello, e non è un fatto tecnico. Per questo l'allineamento
è oggi un'area di ricerca autonoma, ben più di un ritocco finale: [abbiamo
strumenti per orientare il comportamento dei modelli, non garanzie sul
risultato]{.pt-matita}.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello appena pre-addestrato completa il testo e non risponde: è
  un'eco istruita. Il salto verso l'assistente richiede una seconda fase di
  addestramento, molto più breve e mirata, e la sua importanza si vede da un
  dato: nel giudizio delle persone, sulle richieste per cui era stato
  addestrato, un modello piccolo rifinito in questo modo batteva un modello più
  di cento volte più grande {cite}`ouyang2022training`.
- Il tirocinio: una decina di migliaia di compiti già svolti bene (una
  richiesta con accanto la risposta di un professionista), studiati uno per
  uno, e a volte ne bastano mille scelti bene. Il tirocinio non aggiunge
  sapere, che era già in biblioteca, ma insegna che un'istruzione non va
  proseguita, va eseguita. Insegna male, invece, i fatti nuovi, e imparandoli
  il modello prende l'abitudine di rispondere con sicurezza anche su ciò che
  non sa.
- Il lucido da architetto {cite}`hu2022lora`: per rifinire un modello bisogna
  riscriverne i numeri, e riscriverli tutti richiede più memoria di quella che
  quasi chiunque ha. Si congela allora la tabella grande e si impara soltanto
  una coppia di strisce sottili messe accanto: una piccola frazione dei numeri,
  un file da megabyte invece che da gigabyte, e adattamenti che si mettono e si
  tolgono come lucidi sovrapposti a una pianta. Sul lucido entra un cambio di
  tono o di comportamento, mentre una materia intera da imparare da capo vi
  entra male.
- Il palato artificiale {cite}`christiano2017deep`: giudicare è più facile
  che scrivere, quindi alle persone si chiede soltanto quale di due risposte
  preferiscono. Da quei confronti si ricava un giudice automatico, e il modello
  lavora poi per far salire il suo voto, rispettando una regola d'oro appesa in
  cucina: restare vicino alla ricetta di partenza, perché il giudice è
  un'imitazione e ha i suoi punti ciechi.
- Saltare il giudice {cite}`rafailov2023direct`: dagli stessi confronti si
  può imparare direttamente, allargando il distacco fra la risposta preferita
  e la scartata (a volte scendono tutte e due, la scartata di più) e misurando
  sempre i ritocchi rispetto alla ricetta di partenza. Sulla carta la
  destinazione è la stessa, senza addestrare il giudice; nei fatti i due
  metodi divergono, perché il quaderno dei confronti è fermo, mentre il palato
  artificiale assaggia anche i piatti nuovi.
- Mostrare i passaggi {cite}`wei2022chain`: scrivere il ragionamento prima
  della risposta fa sbagliare meno, ma soltanto a un modello che sa fare i
  passaggi (sotto una certa dimensione le catene non aiutano, e a volte
  peggiorano). Risolvere lo stesso problema per strade diverse e tenere la
  risposta più votata aiuta ancora, e i modelli «ragionanti»
  {cite}`guo2025deepseek` si addestrano a stendere una lunga brutta copia.
  Tutto questo richiede tempo e calcolo, e rende soprattutto dove la risposta
  si può verificare.
- Limiti aperti: il modello impara a prendere voti alti più che a essere
  utile (risposte lunghe, sicure di sé, ben impaginate), e la regola d'oro lo
  frena ma non lo corregge; impara a dare ragione a chi lo contraddice; e
  resta la domanda che nessun addestramento risolve: allineato ai gusti di
  chi?
- Il limite dello strumento, non del giudice: un unico voto alla fine di una
  risposta lunga va distribuito su tutto il testo scritto, e così si
  rinforzano anche i passaggi sbagliati di una risposta finita bene. Karpathy
  lo paragona ad aspirare la supervisione con una cannuccia, ma aggiunge che
  ciò che c'era prima era molto peggio.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello pre-addestrato completa il testo e non risponde: il salto verso
  l'assistente avviene nel post-training. In InstructGPT
  {cite}`ouyang2022training` un modello allineato da 1,3 miliardi di
  parametri batteva, nel giudizio umano e sui prompt della sua interfaccia,
  GPT-3 da 175 miliardi.
- SFT, o instruction tuning: la stessa cross-entropia del pre-addestramento,
  mediata sui soli token della risposta, su coppie (istruzione, risposta)
  scritte da persone. Insegna soprattutto il formato (l'ipotesi
  dell'allineamento superficiale {cite}`zhou2023lima`), mentre insegna male i
  fatti nuovi e, nel farlo, aumenta le allucinazioni
  {cite}`gekhman2024newknowledge`.
- LoRA {cite}`hu2022lora`: l'aggiornamento si parametrizza a rango basso
  ($\mathbf{W}_0 + \frac{\alpha}{\rho}\mathbf{B}\mathbf{A}$), la matrice
  originale resta congelata, i parametri addestrabili scendono di due o tre
  ordini di grandezza, e l'adattatore si può fondere prima del deployment
  oppure scambiare a caldo. Per eguagliare il fine-tuning completo servono
  adattatori su tutte le matrici lineari {cite}`dettmers2023qlora`; su un
  dominio intero, come codice o matematica, LoRA ottiene prestazioni
  inferiori, pur dimenticando meno {cite}`biderman2024lora`.
- RLHF {cite}`christiano2017deep` {cite}`ziegler2019finetuning`: confronti
  umani → reward model (Bradley–Terry) → ottimizzazione con PPO, con una
  penalità KL verso il modello di partenza per non finire nei punti ciechi del
  reward model.
- DPO {cite}`rafailov2023direct`: lo stesso obiettivo dell'RLHF con penalità
  KL, senza RL esplicito, cioè una loss supervisionata sulle coppie
  preferita/scartata, con la ricompensa implicita
  $\beta \log (\pi_\theta / \pi_{\text{ref}})$. L'equivalenza è esatta soltanto
  nel limite non parametrico e sulle coppie raccolte, e in pratica i due
  metodi divergono.
- Calcolo al momento della risposta (*test-time compute*): chain-of-thought
  {cite}`wei2022chain`, self-consistency {cite}`wang2023selfconsistency`, e i
  modelli «ragionanti» addestrati con RL su risposte verificabili
  {cite}`guo2025deepseek`, con GRPO, un PPO senza critico. I guadagni sono
  reali, ma concentrati nei domini verificabili, e richiedono più calcolo per
  risposta.
- Limiti aperti: il reward hacking (la legge di Goodhart: oltre una certa
  distanza dal riferimento la ricompensa vera cala, e la penalità KL non sposta
  la curva {cite}`gao2023scaling`), la ruffianeria, e la domanda non tecnica
  «allineato a chi?».
- Limite dello strumento: un ritorno scalare a fine sequenza va ridistribuito
  su tutti i token generati, e quindi rinforza anche i passaggi errati delle
  traiettorie riuscite («sucking supervision through a straw»,
  {cite}`karpathy2025dwarkesh`). Misurando con il pass@$k$, nello studio
  dell'aprile 2025 i modelli addestrati con ricompensa verificabile vincono a
  $k$ piccolo e i modelli base a $k$ grande {cite}`yue2025rlvr`; con
  addestramenti più lunghi, però, il vantaggio può reggere anche a $k$ grande,
  soprattutto sui compiti in cui il modello base è debole {cite}`liu2025prorl`.
  La {doc}`sezione sul dibattito sul rinforzo </AutoSupervisione/dibattito-rl>`
  tratta per esteso entrambe le questioni.
```
`````

Il post-training orienta il comportamento di un modello senza aggiungere molto
a ciò che il modello sa, e l'instruction tuning, in particolare, insegna male i
fatti nuovi. Per fornire al modello le conoscenze che i suoi pesi non
contengono serve un'altra strada, quella descritta nella {doc}`sezione sul
retrieval <rag>`.
